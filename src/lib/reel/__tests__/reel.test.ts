/**
 * Tests for the project store, the media library and the job lifecycle.
 *
 * The store is tested against a real IndexedDB (fake-indexeddb in node), so
 * the schema, the transactions and the error paths are exercised the way
 * the browser will exercise them.
 */

import "fake-indexeddb/auto";

import { afterEach, beforeEach, describe, expect, test } from "bun:test";

import {
  CorruptProjectError,
  MediaTooLargeError,
  StorageQuotaError,
  UnsupportedMediaError,
} from "@/lib/reel/errors";
import {
  MAX_MEDIA_BYTES,
  hashBlob,
  inspectMediaFile,
  sniffMediaType,
} from "@/lib/reel/media-library";
import { JobManager, isJobCancelled } from "@/lib/reel/jobs";
import { migrateDocument, parseProjectDocument } from "@/lib/reel/project-document";
import {
  closeStudioDatabase,
  collectMediaGarbage,
  deleteMedia,
  deleteProject,
  listProjects,
  readMedia,
  readProject,
  resetStudioDatabase,
  writeMedia,
  writeProject,
} from "@/lib/reel/project-store";

function documentOf(name = "Test project", id = "project_1") {
  return {
    schemaVersion: 1,
    id,
    name,
    createdAt: 1000,
    updatedAt: 2000,
    width: 1280,
    height: 720,
    fps: 30,
    clips: [],
    assets: [],
  };
}

beforeEach(async () => {
  await resetStudioDatabase();
});

afterEach(() => {
  closeStudioDatabase();
});

describe("the project store", () => {
  test("keeps a project and reads it back", async () => {
    await writeProject(documentOf());
    const read = await readProject("project_1");
    expect(read.name).toBe("Test project");
    expect(read.width).toBe(1280);
    expect(read.fps).toBe(30);
  });

  test("lists projects with the newest first", async () => {
    await writeProject({ ...documentOf("Older", "a"), updatedAt: 100 });
    await writeProject({ ...documentOf("Newer", "b"), updatedAt: 900 });
    const list = await listProjects();
    expect(list.map((entry) => entry.name)).toEqual(["Newer", "Older"]);
  });

  test("a project that is not there cannot be read", async () => {
    await expect(readProject("missing")).rejects.toBeInstanceOf(CorruptProjectError);
  });

  test("deleting a project removes it", async () => {
    await writeProject(documentOf());
    await deleteProject("project_1");
    await expect(readProject("project_1")).rejects.toBeInstanceOf(CorruptProjectError);
  });

  test("a damaged project is reported rather than thrown away", async () => {
    await writeProject({ ...documentOf(), width: "not a number" } as never);
    const list = await listProjects();
    expect(list).toHaveLength(1);
    expect(list[0].name).toBe("Damaged project");
    await expect(readProject("project_1")).rejects.toBeInstanceOf(CorruptProjectError);
  });

  test("a project from a newer build is refused", async () => {
    await writeProject({ ...documentOf(), schemaVersion: 99 } as never);
    await expect(readProject("project_1")).rejects.toBeInstanceOf(CorruptProjectError);
  });

  test("a project without a version is brought up to date", () => {
    const migrated = migrateDocument(
      {
        id: "old",
        name: "Old project",
        width: 640,
        height: 360,
        fps: 24,
        clips: [],
      },
      "old",
    );
    expect(migrated.schemaVersion).toBe(1);
    expect(migrated.assets).toEqual([]);
  });

  test("a document that is not an object is refused", () => {
    expect(() => parseProjectDocument([1, 2, 3], "x")).toThrow(CorruptProjectError);
  });
});

describe("the media store", () => {
  test("keeps the bytes of a file", async () => {
    const blob = new Blob(["hello"], { type: "text/plain" });
    await writeMedia("hash_1", blob, "text/plain");
    const read = await readMedia("hash_1");
    expect(read).not.toBeNull();
    expect(read!.size).toBe(5);
    expect(await read!.blob.text()).toBe("hello");
  });

  test("media that is not there reads as nothing", async () => {
    expect(await readMedia("nope")).toBeNull();
  });

  test("deleting media removes it", async () => {
    await writeMedia("hash_1", new Blob(["x"]), "text/plain");
    await deleteMedia("hash_1");
    expect(await readMedia("hash_1")).toBeNull();
  });

  test("the same file is only kept once", async () => {
    const blob = new Blob(["same"], { type: "text/plain" });
    const first = await hashBlob(blob);
    const second = await hashBlob(new Blob(["same"], { type: "text/plain" }));
    expect(first).toBe(second);
    await writeMedia(first, blob, "text/plain");
    await writeMedia(second, blob, "text/plain");
    const all = await listProjects();
    expect(all).toHaveLength(0);
  });

  test("media no project uses is swept away", async () => {
    await writeMedia("used", new Blob(["a"]), "text/plain");
    await writeMedia("orphan", new Blob(["b"]), "text/plain");
    await writeProject({
      ...documentOf(),
      assets: [
        {
          id: "asset_1",
          name: "a",
          kind: "video",
          duration: 1,
          width: 10,
          height: 10,
          blobKey: "used",
          hash: "used",
          size: 1,
          mimeType: "video/mp4",
          derived: false,
        },
      ],
    });

    const removed = await collectMediaGarbage();
    expect(removed).toBe(1);
    expect(await readMedia("used")).not.toBeNull();
    expect(await readMedia("orphan")).toBeNull();
  });

  test("a damaged project does not cost another project its media", async () => {
    await writeMedia("used", new Blob(["a"]), "text/plain");
    await writeProject({ ...documentOf(), assets: "not a list" } as never);
    await collectMediaGarbage();
    expect(await readMedia("used")).not.toBeNull();
  });

  test("a device that is full says so", async () => {
    // The quota error is what a browser raises when the disk is full.
    const original = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function put() {
      const error = new Error("quota");
      error.name = "QuotaExceededError";
      throw error;
    };
    try {
      await expect(writeMedia("hash_1", new Blob(["x"]), "text/plain")).rejects.toBeInstanceOf(
        StorageQuotaError,
      );
    } finally {
      IDBObjectStore.prototype.put = original;
    }
  });
});

describe("the media library", () => {
  test("recognises a video by its own bytes", () => {
    const mp4 = new Uint8Array(16);
    mp4.set([0x00, 0x00, 0x00, 0x18], 0);
    mp4.set([0x66, 0x74, 0x79, 0x70], 4);
    mp4.set([0x69, 0x73, 0x6f, 0x6d], 8);
    expect(sniffMediaType(mp4)?.kind).toBe("video");
  });

  test("recognises a png and a wav", () => {
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    expect(sniffMediaType(png)?.kind).toBe("image");

    const wav = new Uint8Array(16);
    wav.set([0x52, 0x49, 0x46, 0x46], 0);
    wav.set([0x57, 0x41, 0x56, 0x45], 8);
    expect(sniffMediaType(wav)?.kind).toBe("audio");
  });

  test("a file that is not media is refused", async () => {
    const file = new File([new Uint8Array([1, 2, 3, 4, 5])], "notes.txt");
    await expect(inspectMediaFile(file)).rejects.toBeInstanceOf(UnsupportedMediaError);
  });

  test("an empty file is refused", async () => {
    const file = new File([], "empty.mp4");
    await expect(inspectMediaFile(file)).rejects.toBeInstanceOf(UnsupportedMediaError);
  });

  test("a file that is too large is refused", async () => {
    const file = new File([new Uint8Array([0x66, 0x74, 0x79, 0x70])], "big.mp4");
    Object.defineProperty(file, "size", { value: MAX_MEDIA_BYTES + 1 });
    await expect(inspectMediaFile(file)).rejects.toBeInstanceOf(MediaTooLargeError);
  });

  test("the same file always has the same hash", async () => {
    const a = new Blob([new Uint8Array([1, 2, 3])]);
    const b = new Blob([new Uint8Array([1, 2, 3])]);
    expect(await hashBlob(a)).toBe(await hashBlob(b));
  });
});

describe("the job lifecycle", () => {
  test("a job runs and completes", async () => {
    const manager = new JobManager();
    const handle = manager.start("browser-export", "Export", async ({ report }) => {
      report(0.5);
      return "done";
    });
    expect(await handle.promise).toBe("done");
    expect(manager.get(handle.id)?.state).toBe("completed");
    expect(manager.get(handle.id)?.progress).toBe(1);
  });

  test("a job that throws fails and says why", async () => {
    const manager = new JobManager();
    const handle = manager.start("browser-export", "Export", async () => {
      throw new Error("the disk is full");
    });
    await expect(handle.promise).rejects.toThrow("the disk is full");
    expect(manager.get(handle.id)?.state).toBe("failed");
    expect(manager.get(handle.id)?.error).toBe("the disk is full");
  });

  test("a cancelled job is cancelled, not failed", async () => {
    const manager = new JobManager();
    const handle = manager.start("browser-export", "Export", async ({ signal }) => {
      await new Promise((resolve) => setTimeout(resolve, 50));
      if (signal.aborted) throw new DOMException("cancelled", "AbortError");
      return "done";
    });
    manager.cancel(handle.id);
    const reason = await handle.promise.then(
      () => null,
      (error: unknown) => error,
    );
    expect(isJobCancelled(reason)).toBe(true);
    expect(manager.get(handle.id)?.state).toBe("cancelled");
    expect(manager.get(handle.id)?.error).toBeNull();
  });

  test("a job that is cancelled reports the abort to its runner", async () => {
    const manager = new JobManager();
    let aborted = false;
    const handle = manager.start("browser-export", "Export", async ({ signal }) => {
      signal.addEventListener("abort", () => {
        aborted = true;
      });
      await new Promise((resolve) => setTimeout(resolve, 20));
      return "done";
    });
    manager.cancel(handle.id);
    await handle.promise.catch(() => undefined);
    expect(aborted).toBe(true);
  });

  test("progress is reported and clamped", async () => {
    const manager = new JobManager();
    const seen: (number | null)[] = [];
    manager.subscribe((jobs) => seen.push(jobs[0]?.progress ?? null));
    const handle = manager.start("browser-export", "Export", async ({ report }) => {
      report(2);
      report(-1);
      return "done";
    });
    await handle.promise;
    expect(seen.some((value) => value === 1)).toBe(true);
  });

  test("a job that is already finished cannot be cancelled", async () => {
    const manager = new JobManager();
    const handle = manager.start("browser-export", "Export", async () => "done");
    await handle.promise;
    expect(manager.cancel(handle.id)).toBe(false);
  });
});
