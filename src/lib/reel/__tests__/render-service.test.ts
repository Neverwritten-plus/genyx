/**
 * Tests for the server-side render service.
 *
 * The service runs the python compositor for real, so these tests check the
 * things that matter most: that a render produces a file, that a cancelled
 * render leaves nothing behind on the disk, and that the folder the render
 * worked in is never left over.
 */

import { existsSync } from "node:fs";
import { readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import {
  MAX_CONCURRENT_RENDERS,
  RenderBusyError,
  cancelRenderJob,
  clearRenderJobs,
  getRenderJob,
  listRenderJobs,
  readPersistedJobs,
  readRenderOutput,
  startRender,
} from "@/lib/reel/server/render-service";

const ROOT = path.join(tmpdir(), "genyx-reel");

function plan(duration: number, width = 64, height = 48) {
  return {
    width,
    height,
    fps: 10,
    clips: [
      {
        id: "clip_1",
        kind: "video",
        assetId: "asset_1",
        name: "one.mp4",
        start: 0,
        duration,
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

/** A small but real MP4, made with the same encoder the compositor uses. */
async function makeVideo(): Promise<Buffer> {
  const { execFile } = await import("node:child_process");
  const { promisify } = await import("node:util");
  const run = promisify(execFile);
  const target = path.join(tmpdir(), "genyx-render-test-input.mp4");
  const script = `
import numpy as np, sys
from genyx.media import write_video
frames = np.zeros((10, 48, 64, 3), dtype=np.uint8)
frames[:, :, :] = np.array([200, 40, 40], dtype=np.uint8)
write_video(sys.argv[1], frames, fps=10)
`;
  await run("python3", ["-c", script, target], {
    cwd: path.resolve(process.cwd()),
  });
  const { readFile } = await import("node:fs/promises");
  return readFile(target);
}

async function waitForState(
  id: string,
  wanted: string[],
  timeoutMs = 120000,
): Promise<string> {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    const job = await getRenderJob(id);
    if (job && wanted.includes(job.state)) return job.state;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  return (await getRenderJob(id))?.state ?? "unknown";
}

afterAll(async () => {
  await clearRenderJobs();
});

describe("the server render service", () => {
  test("a render produces a file and reports how long it is", async () => {
    const bytes = await makeVideo();
    const job = await startRender({
      plan: plan(1),
      files: [{ assetId: "asset_1", name: "one.mp4", bytes }],
    });

    expect(job.state).toBe("running");
    expect(job.id.startsWith("render_")).toBe(true);

    const state = await waitForState(job.id, ["completed", "failed"]);
    expect(state).toBe("completed");

    const finished = await getRenderJob(job.id);
    expect(finished?.progress).toBe(1);
    expect(finished?.duration).toBeCloseTo(1, 1);
    expect(finished?.bytes).toBeGreaterThan(0);

    const output = await readRenderOutput(job.id);
    expect(output).not.toBeNull();
    expect(output?.length ?? 0).toBe(finished?.bytes ?? 0);

    // The working folder is removed once the job is done.
    expect(existsSync(path.join(ROOT, job.id))).toBe(false);
  }, 150000);

  test("a cancelled render removes everything it wrote", async () => {
    const bytes = await makeVideo();
    const job = await startRender({
      plan: plan(300),
      files: [{ assetId: "asset_1", name: "one.mp4", bytes }],
    });

    const cancelled = await cancelRenderJob(job.id);
    expect(cancelled).toBe(true);
    expect((await getRenderJob(job.id))?.state).toBe("cancelled");

    // The folder the render worked in, and every file in it, is gone.
    expect(existsSync(path.join(ROOT, job.id))).toBe(false);

    // A job that has already finished cannot be cancelled again.
    expect(await cancelRenderJob(job.id)).toBe(false);
  }, 60000);

  test("a render that was never started is not known", async () => {
    expect(await getRenderJob("render_does_not_exist")).toBeNull();
    expect(
      (await listRenderJobs()).every((job) => job.id !== "render_does_not_exist"),
    ).toBe(true);
  });

  test("no working folder is left over once the jobs are done", async () => {
    await clearRenderJobs();
    const left = existsSync(ROOT)
      ? (await readdir(ROOT)).filter((name) => name !== "holding")
      : [];
    expect(left).toEqual([]);
  });

  test("a finished render is still known after the server restarts", async () => {
    const bytes = await makeVideo();
    const job = await startRender({
      plan: plan(1),
      files: [{ assetId: "asset_1", name: "one.mp4", bytes }],
    });
    expect(await waitForState(job.id, ["completed", "failed"])).toBe("completed");

    // The record is written down beside the file, so a server that restarts
    // can still answer for the render.
    const metadata = path.join(ROOT, "holding", `${job.id}.json`);
    expect(existsSync(metadata)).toBe(true);

    const restored = await readPersistedJobs();
    expect(restored.some((entry) => entry.id === job.id)).toBe(true);

    const output = await readRenderOutput(job.id);
    expect(output).not.toBeNull();
    expect(output?.length ?? 0).toBeGreaterThan(0);
  }, 150000);

  test("the machine will not take more renders than it can run at once", async () => {
    const bytes = await makeVideo();
    const started: string[] = [];
    let refused = 0;

    for (let index = 0; index < MAX_CONCURRENT_RENDERS + 1; index += 1) {
      try {
        const job = await startRender({
          plan: plan(120),
          files: [{ assetId: "asset_1", name: "one.mp4", bytes }],
        });
        started.push(job.id);
      } catch (error) {
        expect(error).toBeInstanceOf(RenderBusyError);
        refused += 1;
      }
    }

    expect(started.length).toBe(MAX_CONCURRENT_RENDERS);
    expect(refused).toBe(1);

    for (const id of started) {
      await cancelRenderJob(id);
    }
  }, 120000);
});
