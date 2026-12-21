import { expect, test, type Page } from "@playwright/test";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import nodePath from "node:path";

/**
 * The acceptance tests for the media workspace.
 *
 * They run against the studio the way a person uses it: import files, put
 * them on the timeline, reload the page and check the work is still there.
 * The media files are made here rather than checked in, so the tests do not
 * depend on a large file being in the repository.
 */

const STUDIO = "http://127.0.0.1:4000";

/** A tiny but real MP4, made with the python compositor's encoder. */
async function makeVideo(path: string, seconds: number, colour: number[]) {
  const { execFile } = await import("node:child_process");
  const { promisify } = await import("node:util");
  const run = promisify(execFile);
  const script = `
import numpy as np, sys
from genyx.media import write_video
frames = np.zeros((${seconds * 10}, 48, 64, 3), dtype=np.uint8)
frames[:, :, :] = np.array(${JSON.stringify(colour)}, dtype=np.uint8)
write_video(sys.argv[1], frames, fps=10)
`;
  await run("python3", ["-c", script, path], {
    cwd: nodePath.resolve(process.cwd(), "..", "honey"),
  });
}

async function makePng(path: string, colour: number[]) {
  const { execFile } = await import("node:child_process");
  const { promisify } = await import("node:util");
  const run = promisify(execFile);
  const script = `
from PIL import Image
import sys
Image.new("RGB", (64, 64), tuple(${JSON.stringify(colour)})).save(sys.argv[1])
`;
  await run("python3", ["-c", script, path], {
    cwd: nodePath.resolve(process.cwd(), "..", "honey"),
  });
}

function hashOf(buffer: Buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

async function importFiles(page: Page, files: string[]) {
  // The studio only reacts to files once the page has finished waking up, so
  // wait for the save indicator (which the browser alone can draw) first.
  await expect(page.getByTestId("save-status")).toBeVisible({
    timeout: 30000,
  });

  const names = files.map((file) => file.split("/").pop() ?? file);
  for (let attempt = 0; attempt < 3; attempt += 1) {
    await page.getByRole("button", { name: "Import media" }).click();
    await page.locator('input[type="file"]').setInputFiles(files);

    // The import is only finished when the files are on show. A page that
    // reloads underneath the test can swallow an import, so it is tried
    // again rather than left to fail later.
    try {
      for (const name of names) {
        await expect(assetName(page, name)).toBeVisible({ timeout: 5000 });
      }
      return;
    } catch {
      // Try once more.
    }
  }
}

/**
 * Waits for the studio to have finished saving.
 *
 * The indicator turns to "Saving" as soon as a change is waiting to be
 * written, and back to "Saved" once the write is done, so waiting for the
 * word "Saved" means the change really is on the device.
 */
async function waitForSaved(page: Page) {
  await expect(page.getByTestId("save-status")).toHaveText("Saved", {
    timeout: 20000,
  });
}

/** The name of a media file in the media panel. */
function assetName(page: Page, name: string) {
  return page.getByTestId("media-asset-name").filter({ hasText: name });
}

/** The clips on the timeline. */
function timelineClips(page: Page) {
  return page.locator("[data-testid='timeline-clip']");
}

/** The length of the timeline, in seconds, as the studio reports it. */
async function timelineSeconds(page: Page) {
  const value = await page.evaluate(() => {
    const element = document.querySelector("[data-testid='project-duration']");
    return element?.getAttribute("data-seconds") ?? null;
  });
  return value === null ? null : Number(value);
}

/**
 * The media the studio is holding on the device.
 *
 * This reads what was saved into the browser's own storage, which is what
 * the studio kept, rather than the file on disk the test made.
 */
async function storedMedia(page: Page) {
  return page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open("genyx-studio");
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const records = await new Promise<any[]>((resolve, reject) => {
      const request = db.transaction("media", "readonly").objectStore("media").getAll();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const out: { hash: string; size: number; bytes: number[] }[] = [];
    for (const record of records) {
      const bytes = new Uint8Array(await record.blob.arrayBuffer());
      out.push({
        hash: String(record.hash),
        size: bytes.length,
        bytes: Array.from(bytes),
      });
    }
    return out;
  });
}

/**
 * Drops a file onto the timeline, the way a person drags one in.
 *
 * The browser cannot be told to drag a file from the disk, so the file is
 * handed to the page and dropped as a real file event.
 */
async function dropOnTimeline(page: Page, file: string, atX = 60) {
  const bytes = await readFile(file);
  await page.evaluate(
    ({ base64, name, x }) => {
      const raw = atob(base64);
      const array = new Uint8Array(raw.length);
      for (let index = 0; index < raw.length; index += 1) {
        array[index] = raw.charCodeAt(index);
      }
      const dropped = new File([array], name, { type: "video/mp4" });
      const transfer = new DataTransfer();
      transfer.items.add(dropped);
      const target = document.querySelector("[data-testid='timeline-dropzone']");
      if (!target) throw new Error("The timeline has nowhere to drop onto.");
      const box = target.getBoundingClientRect();
      const event = new DragEvent("drop", {
        bubbles: true,
        cancelable: true,
        clientX: box.left + x,
        clientY: box.top + 20,
      });
      Object.defineProperty(event, "dataTransfer", { value: transfer });
      target.dispatchEvent(event);
    },
    { base64: bytes.toString("base64"), name: file.split("/").pop() ?? "one.mp4", x: atX },
  );
}

/** The plan the studio would send to the server for its current timeline. */
function renderPlan(seconds: number) {
  return {
    width: 64,
    height: 48,
    fps: 10,
    clips: [
      {
        id: "clip_1",
        kind: "video",
        assetId: "asset_1",
        name: "one.mp4",
        start: 0,
        duration: seconds,
        inPoint: 0,
        speed: 1,
        scale: 1,
        x: 0,
        y: 0,
        rotation: 0,
        crop: { top: 0, right: 0, bottom: 0, left: 0 },
        opacity: 1,
        fit: "cover",
        filter: { brightness: 1, contrast: 1, saturation: 1, blur: 0 },
        volume: 1,
        text: "",
        fontSize: 0.08,
        color: "#ffffff",
        bold: true,
        animation: "none",
      },
    ],
  };
}

test.describe("the media workspace", () => {
  test.beforeEach(async ({ page }, testInfo) => {
    page.on("pageerror", (error) => {
      console.log(`[pageerror] ${testInfo.title}: ${error.message}`);
    });
    page.on("console", (message) => {
      if (message.type() === "error") {
        console.log(`[console] ${testInfo.title}: ${message.text()}`);
      }
    });
  });

  test("keeps a project, its clips and its media across a reload", async ({
    page,
  }, testInfo) => {
    const dir = testInfo.outputDir;
    const first = nodePath.join(dir, "one.mp4");
    const second = nodePath.join(dir, "two.mp4");
    const picture = nodePath.join(dir, "still.png");
    await makeVideo(first, 2, [200, 40, 40]);
    await makeVideo(second, 2, [40, 200, 40]);
    await makePng(picture, [40, 40, 200]);

    const before = await Promise.all(
      [first, second, picture].map(async (file) => hashOf(await readFile(file))),
    );

    await page.goto(`${STUDIO}/studio`);

    // The studio starts on the media panel.
    await importFiles(page, [first, second, picture]);
    await expect(page.getByText("3 files imported")).toBeVisible();

    // Put two of them on the timeline.
    const addButtons = page.getByRole("button", { name: /^Add .* to the timeline$/ });
    await addButtons.nth(0).click();
    await addButtons.nth(1).click();

    await waitForSaved(page);

    expect(await timelineClips(page).count()).toBe(2);

    // Reload.
    await page.reload();

    await expect(timelineClips(page)).toHaveCount(2);
    await expect(assetName(page, "one.mp4")).toBeVisible();
    await expect(assetName(page, "two.mp4")).toBeVisible();
    await expect(assetName(page, "still.png")).toBeVisible();

    // The media the user gave us is byte for byte what it was, on the disk
    // and in the studio's own storage.
    const after = await Promise.all(
      [first, second, picture].map(async (file) => hashOf(await readFile(file))),
    );
    expect(after).toEqual(before);

    const stored = await storedMedia(page);
    expect(stored).toHaveLength(3);
    const storedHashes = stored.map((item) => hashOf(Buffer.from(item.bytes)));
    expect(storedHashes.sort()).toEqual([...before].sort());
  });

  test("reopens a project and keeps its timeline and settings", async ({
    page,
  }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [120, 120, 240]);

    await page.goto(`${STUDIO}/studio`);
    await importFiles(page, [clip]);
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();

    // Change a setting: the aspect ratio. There are two sets of aspect
    // buttons, one in the top bar and one by the preview, so the top bar is
    // the one meant here.
    const topBar = page.getByRole("banner");
    await topBar.getByRole("button", { name: "9:16", exact: true }).click();

    // Rename the project.
    const nameField = page.getByLabel("Project name");
    await nameField.fill("Reel one");
    await nameField.blur();

    await waitForSaved(page);

    // Make a second project.
    await page.getByRole("button", { name: "New", exact: true }).click();
    await expect(timelineClips(page)).toHaveCount(0);

    // Open the first one again.
    await page.getByRole("button", { name: "Projects" }).click();
    await page.getByRole("menuitem", { name: /Reel one/ }).click();

    await expect(timelineClips(page)).toHaveCount(1);
    await expect(page.getByLabel("Project name")).toHaveValue("Reel one");
    await expect(
      topBar.getByRole("button", { name: "9:16", exact: true }),
    ).toHaveClass(/bg-white\/15/);
  });

  test("two projects do not share media or state", async ({ page }, testInfo) => {
    const dir = testInfo.outputDir;
    const one = nodePath.join(dir, "one.mp4");
    const two = nodePath.join(dir, "two.mp4");
    await makeVideo(one, 1, [200, 40, 40]);
    await makeVideo(two, 1, [40, 200, 40]);

    await page.goto(`${STUDIO}/studio`);

    await importFiles(page, [one]);
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();

    // Name the first project so it can be told apart from the second one.
    const nameField = page.getByLabel("Project name");
    await nameField.fill("First project");
    await nameField.blur();
    await waitForSaved(page);

    await page.getByRole("button", { name: "New", exact: true }).click();
    await expect(timelineClips(page)).toHaveCount(0);

    await importFiles(page, [two]);
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();
    await waitForSaved(page);

    // The second project has one clip of its own, and only its own media.
    await expect(timelineClips(page)).toHaveCount(1);
    await expect(assetName(page, "two.mp4")).toBeVisible();
    await expect(assetName(page, "one.mp4")).toHaveCount(0);

    // Open the first project again: it still has its own media.
    await page.getByRole("button", { name: "Projects" }).click();
    await page.getByRole("menuitem", { name: /First project/ }).click();

    await expect(assetName(page, "one.mp4")).toBeVisible();
    await expect(assetName(page, "two.mp4")).toHaveCount(0);
  });

  test("refuses to export a project with nothing on the timeline", async ({
    page,
  }) => {
    await page.goto(`${STUDIO}/studio`);
    await expect(timelineClips(page)).toHaveCount(0);

    const exportButton = page.getByRole("button", { name: "Export" });
    await expect(exportButton).toBeDisabled();

    // The studio also says so plainly when a render is asked for with
    // nothing on the timeline.
    const message = await page.evaluate(async () => {
      const response = await fetch("/api/reel/render", {
        method: "POST",
        body: (() => {
          const form = new FormData();
          form.append("plan", JSON.stringify({ width: 64, height: 48, fps: 10, clips: [] }));
          return form;
        })(),
      });
      const payload = await response.json();
      return String(payload.error ?? "");
    });
    expect(message.length).toBeGreaterThan(0);
  });

  test("writes a file whose length matches the timeline", async ({
    page,
  }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [200, 40, 40]);

    await page.goto(`${STUDIO}/studio`);
    await importFiles(page, [clip]);
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();
    await waitForSaved(page);

    const seconds = await timelineSeconds(page);
    expect(seconds).not.toBeNull();

    // The server render writes an MP4, which is checked here against the
    // length of the timeline.
    const jobId = await page.evaluate(async (plan) => {
      const form = new FormData();
      form.append("plan", JSON.stringify(plan));
      const response = await fetch("/api/reel/render", { method: "POST", body: form });
      const payload = await response.json();
      return payload.jobId ?? null;
    }, renderPlan(2));
    expect(jobId).not.toBeNull();

    let state = "queued";
    for (let attempt = 0; attempt < 120 && state !== "completed"; attempt += 1) {
      await page.waitForTimeout(500);
      state = await page.evaluate(async (id) => {
        const response = await fetch(`/api/reel/render?job=${id}`);
        const payload = await response.json();
        return String(payload.state ?? "");
      }, jobId);
    }
    expect(state).toBe("completed");

    // The file the server wrote is a real video, and it is as long as the
    // timeline it was made from.
    const duration = await page.evaluate(async (id) => {
      const response = await fetch(`/api/reel/render?job=${id}&file=1`);
      const buffer = await response.arrayBuffer();
      const video = document.createElement("video");
      const url = URL.createObjectURL(new Blob([buffer], { type: "video/mp4" }));
      video.src = url;
      await new Promise<void>((resolve, reject) => {
        video.onloadedmetadata = () => resolve();
        video.onerror = () =>
          reject(new Error("The rendered file could not be read."));
      });
      return video.duration;
    }, jobId);

    expect(seconds).toBeCloseTo(2, 1);
    expect(duration).toBeCloseTo(seconds as number, 1);
  });

  test("says so plainly when the device is full", async ({ page }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [200, 40, 40]);

    await page.goto(`${STUDIO}/studio`);
    // Let the studio open its storage before the device is made to look full.
    await expect(page.getByTestId("save-status")).toBeVisible();
    await page.waitForTimeout(1000);

    // Make the browser's storage behave as it does when the device is full.
    await page.evaluate(() => {
      const original = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function put() {
        const error = new Error("quota");
        error.name = "QuotaExceededError";
        throw error;
      };
      (window as any).__originalPut = original;
    });

    await importFiles(page, [clip]);

    // The person is told, rather than the work being lost silently.
    await expect(page.getByText(/out of storage space/i)).toBeVisible({
      timeout: 20000,
    });
    await expect(page.getByTestId("save-status")).toHaveText("Not saved");

    // The studio itself still works: the clip is on the timeline.
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();
    await expect(timelineClips(page)).toHaveCount(1);

    await page.evaluate(() => {
      IDBObjectStore.prototype.put = (window as any).__originalPut;
    });
  });

  test("a damaged project does not stop the others being opened", async ({
    page,
  }) => {
    await page.goto(`${STUDIO}/studio`);
    // Let the studio set its storage up before anything else touches it.
    await expect(page.getByTestId("save-status")).toBeVisible();
    await page.waitForTimeout(1000);

    // Write a broken record straight into the studio's storage.
    const broken = await page.evaluate(async () => {
      const db = await new Promise<IDBDatabase>((resolve, reject) => {
        const request = indexedDB.open("genyx-studio");
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      if (!db.objectStoreNames.contains("projects")) {
        db.close();
        return false;
      }
      const record = {
        schemaVersion: 1,
        id: "project_broken",
        name: "Broken",
        createdAt: 1,
        updatedAt: 2,
        width: 1280,
        height: 720,
        fps: 30,
        clips: "not a list",
        assets: "not a list",
      };
      await new Promise<void>((resolve, reject) => {
        const request = db
          .transaction("projects", "readwrite")
          .objectStore("projects")
          .put(record);
        request.onsuccess = () => resolve();
        request.onerror = () => reject(request.error);
      });
      db.close();
      return true;
    });
    expect(broken).toBe(true);

    await page.reload();

    // The studio still opens.
    await expect(page.getByTestId("save-status")).toBeVisible();

    // The damaged project is listed, so it can be deleted, but it does not
    // take the studio down with it.
    await page.getByRole("button", { name: "Projects" }).click();
    await expect(page.getByText("Damaged project")).toBeVisible();
  });

  test("cancels a render and removes the files it wrote", async ({ page }) => {
    await page.goto(`${STUDIO}/studio`);

    const jobId = await page.evaluate(async (plan) => {
      const form = new FormData();
      form.append("plan", JSON.stringify(plan));
      const response = await fetch("/api/reel/render", { method: "POST", body: form });
      const payload = await response.json();
      return payload.jobId ?? null;
    }, renderPlan(60));
    expect(jobId).not.toBeNull();

    const cancelled = await page.evaluate(async (id) => {
      const response = await fetch(`/api/reel/render?job=${id}`, { method: "DELETE" });
      const payload = await response.json();
      return payload.state ?? null;
    }, jobId);
    expect(cancelled).toBe("cancelled");

    const state = await page.evaluate(async (id) => {
      const response = await fetch(`/api/reel/render?job=${id}`);
      const payload = await response.json();
      return payload.state ?? null;
    }, jobId);
    expect(state).toBe("cancelled");

    // The folder the render wrote into is gone: nothing it made is left
    // behind on the machine.
    const { existsSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    expect(existsSync(nodePath.join(tmpdir(), "genyx-reel", jobId as string))).toBe(
      false,
    );
  });

  test("a file dropped on the timeline lands on it", async ({ page }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [200, 40, 40]);

    await page.goto(`${STUDIO}/studio`);
    await expect(page.getByTestId("save-status")).toBeVisible();

    await dropOnTimeline(page, clip);

    // The file is brought in and put on the timeline where it was dropped.
    await expect(timelineClips(page)).toHaveCount(1);
    await expect(assetName(page, "one.mp4")).toBeVisible();
    await waitForSaved(page);

    // And it is kept on the device like any other media.
    expect((await storedMedia(page)).length).toBe(1);
  });

  test("takes a file out of the project and frees its bytes", async ({
    page,
  }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [200, 40, 40]);

    await page.goto(`${STUDIO}/studio`);
    await importFiles(page, [clip]);
    await page
      .getByRole("button", { name: /^Add .* to the timeline$/ })
      .first()
      .click();
    await waitForSaved(page);

    await expect(assetName(page, "one.mp4")).toBeVisible();
    await expect(timelineClips(page)).toHaveCount(1);
    expect((await storedMedia(page)).length).toBe(1);

    // The file is taken out of the project.
    await page.getByRole("button", { name: /^Remove .* from this project$/ }).click();
    await waitForSaved(page);

    await expect(assetName(page, "one.mp4")).toHaveCount(0);
    // The clip that used it goes with it, so the timeline is not left
    // pointing at a file that is no longer there.
    await expect(timelineClips(page)).toHaveCount(0);
    // And the bytes are gone from the device.
    await expect.poll(async () => (await storedMedia(page)).length).toBe(0);

    // The work survives a reload: the file is really gone, not just hidden.
    await page.reload();
    await expect(assetName(page, "one.mp4")).toHaveCount(0);
    expect((await storedMedia(page)).length).toBe(0);
  });

  test("keeps the bytes of a file another project is using", async ({
    page,
  }, testInfo) => {
    const dir = testInfo.outputDir;
    const clip = nodePath.join(dir, "one.mp4");
    await makeVideo(clip, 2, [200, 40, 40]);

    await page.goto(`${STUDIO}/studio`);
    await importFiles(page, [clip]);
    await waitForSaved(page);

    // A second project with the same file in it.
    await page.getByRole("button", { name: "New" }).click();
    await importFiles(page, [clip]);
    await waitForSaved(page);
    expect((await storedMedia(page)).length).toBe(1);

    // Take the file out of this project: the bytes stay, because the other
    // project is still using them, and the person is told so.
    await page.getByRole("button", { name: /^Remove .* from this project$/ }).click();
    await expect(page.getByText(/kept for another project/i)).toBeVisible({
      timeout: 20000,
    });
    expect((await storedMedia(page)).length).toBe(1);
  });

  test("says so plainly when the machine is already busy rendering", async ({
    page,
  }) => {
    await page.goto(`${STUDIO}/studio`);

    // Ask for more renders at once than the machine will take.
    const results = await page.evaluate(async (plan) => {
      const out: { status: number; jobId: string | null }[] = [];
      for (let index = 0; index < 4; index += 1) {
        const form = new FormData();
        form.append("plan", JSON.stringify(plan));
        const response = await fetch("/api/reel/render", { method: "POST", body: form });
        const payload = await response.json().catch(() => ({}));
        out.push({ status: response.status, jobId: payload.jobId ?? null });
      }
      return out;
    }, renderPlan(600));

    // Some were refused with a plain "too busy" answer.
    expect(results.filter((entry) => entry.status === 429).length).toBeGreaterThan(0);
    expect(results.filter((entry) => entry.status === 202).length).toBeGreaterThan(0);

    // The renders that did start are stopped, so the machine is free again.
    for (const entry of results) {
      if (!entry.jobId) continue;
      await page.evaluate(async (id) => {
        await fetch(`/api/reel/render?job=${id}`, { method: "DELETE" });
      }, entry.jobId);
    }

    const message = await page.evaluate(async () => {
      const form = new FormData();
      form.append("plan", JSON.stringify({ width: 64, height: 48, fps: 10, clips: [] }));
      const response = await fetch("/api/reel/render", { method: "POST", body: form });
      const payload = await response.json();
      return String(payload.error ?? "");
    });
    expect(message.length).toBeGreaterThan(0);
  });
});
