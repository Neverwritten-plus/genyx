/**
 * The server-side render service.
 *
 * The browser can record a timeline, but that ties up the tab and produces
 * a WebM. This service takes the same timeline, writes it out with the
 * python compositor, and hands back a proper MP4.
 *
 * Every render gets its own folder under the system temporary directory,
 * its own job record, and a hard limit on how long it may run. Nothing is
 * kept after it is finished: the finished file is moved to a holding
 * folder that is swept away after an hour, and everything else is deleted
 * as soon as the job ends.
 *
 * The service never runs a command that the request could shape. The
 * command is fixed, the plan is written to a file, and the media files are
 * written next to it with names this module chose.
 */

import { spawn, type ChildProcess } from "node:child_process";
import type { Dirent } from "node:fs";
import { mkdir, open, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { findServerRoot } from "@/lib/server-root";

const PROJECT_ROOT = findServerRoot();
const PYTHON = process.env.GENYX_PYTHON || process.env.HONEY_PYTHON || "python3.11";

const ROOT = path.join(tmpdir(), "genyx-reel");
const HOLDING = path.join(ROOT, "holding");

export const MAX_FILES = 12;
export const MAX_FILE_BYTES = 256 * 1024 * 1024;
export const MAX_TOTAL_BYTES = 512 * 1024 * 1024;
export const MAX_PLAN_BYTES = 512 * 1024;
export const MAX_RENDER_SECONDS = 600;
/** How many renders may run at the same time on this machine. */
export const MAX_CONCURRENT_RENDERS = 2;
/** How long a finished file is kept before it is swept away. */
export const HOLDING_MS = 60 * 60 * 1000;
/** How long a job folder left behind by an earlier run is kept. */
export const STALE_JOB_MS = 6 * 60 * 60 * 1000;

/** Raised when the machine is already busy with other renders. */
export class RenderBusyError extends Error {
  constructor() {
    super("This machine is already busy with other renders.");
    this.name = "RenderBusyError";
  }
}

export type ServerRenderState =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type ServerRenderJob = {
  id: string;
  state: ServerRenderState;
  progress: number | null;
  error: string | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  bytes: number | null;
  duration: number | null;
};

type Job = ServerRenderJob & {
  child: ChildProcess | null;
  dir: string;
  output: string | null;
};

const jobs = new Map<string, Job>();

/**
 * The job records that outlive the process.
 *
 * A finished render is written next to its file, so a server that restarts
 * can still answer "that render is ready" and hand back the file, instead of
 * telling the browser the render is unknown.
 */
type PersistedJob = ServerRenderJob & { output: string };

function metadataPath(id: string): string {
  return path.join(HOLDING, `${id}.json`);
}

function viewOf(job: Job): ServerRenderJob {
  const { child: _child, dir: _dir, output: _output, ...view } = job;
  return view;
}

let restored = false;

/**
 * The render records that are written down on the disk.
 *
 * These are the renders that finished and are still being kept, so a server
 * that has just started can answer for them.
 */
export async function readPersistedJobs(): Promise<PersistedJob[]> {
  const found: PersistedJob[] = [];
  let files: string[] = [];
  try {
    files = await readdir(HOLDING);
  } catch {
    return found;
  }
  for (const file of files) {
    if (!file.endsWith(".json")) continue;
    try {
      const raw = await readFile(path.join(HOLDING, file), "utf8");
      const record = JSON.parse(raw) as PersistedJob;
      if (typeof record?.id === "string") found.push(record);
    } catch {
      // A record that cannot be read is left alone.
    }
  }
  return found;
}

/**
 * Brings back the renders that finished before the server restarted.
 *
 * Only finished renders can be brought back: a render that was still running
 * when the process stopped left nothing behind to keep.
 */
async function restorePersistedJobs(): Promise<void> {
  if (restored) return;
  restored = true;
  for (const record of await readPersistedJobs()) {
    const id = record.id;
    if (jobs.has(id)) continue;
    try {
      if (record.state !== "completed") continue;
      const output = path.join(HOLDING, `${id}.mp4`);
      const info = await stat(output).catch(() => null);
      if (!info) continue;
      jobs.set(id, {
        ...record,
        output,
        bytes: info.size,
        child: null,
        dir: path.join(ROOT, id),
      });
    } catch {
      // A record that cannot be read is simply not brought back.
    }
  }
}
function now() {
  return Date.now();
}

export async function getRenderJob(id: string): Promise<ServerRenderJob | null> {
  await restorePersistedJobs();
  const job = jobs.get(id);
  if (!job) return null;
  return viewOf(job);
}

export async function listRenderJobs(): Promise<ServerRenderJob[]> {
  await restorePersistedJobs();
  return Array.from(jobs.values())
    .map(viewOf)
    .sort((a, b) => b.createdAt - a.createdAt);
}

function safeExtension(name: string) {
  const match = /\.[a-z0-9]{1,8}$/i.exec(name);
  const extension = match ? match[0].toLowerCase() : ".bin";
  return /^\.[a-z0-9]+$/.test(extension) ? extension : ".bin";
}

async function sweepHolding(): Promise<void> {
  try {
    const files = await readdir(HOLDING).catch(() => [] as string[]);
    const cutoff = now() - HOLDING_MS;
    for (const file of files) {
      const target = path.join(HOLDING, file);
      const info = await stat(target).catch(() => null);
      if (info && info.mtimeMs < cutoff) {
        await rm(target, { force: true }).catch(() => undefined);
        // The record that goes with the file goes with it.
        const other = file.endsWith(".json")
          ? `${file.slice(0, -".json".length)}.mp4`
          : `${file.slice(0, -".mp4".length)}.json`;
        await rm(path.join(HOLDING, other), { force: true }).catch(() => undefined);
      }
    }
  } catch {
    // A sweep that fails is not worth failing a render over.
  }
}

/**
 * Removes job folders left behind by an earlier run of the server.
 *
 * The job records live in memory, so a folder whose job is no longer known
 * can only be left over from a process that has since stopped. They are
 * swept once the folder is old enough that no live job could still own it.
 */
async function sweepStaleJobs(): Promise<void> {
  try {
    const entries = await readdir(ROOT, { withFileTypes: true }).catch(
      () => [] as Dirent[],
    );
    const cutoff = now() - STALE_JOB_MS;
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      if (entry.name === "holding") continue;
      const target = path.join(ROOT, entry.name);
      const info = await stat(target).catch(() => null);
      if (info && info.mtimeMs < cutoff) {
        await rm(target, { recursive: true, force: true }).catch(() => undefined);
      }
    }
  } catch {
    // A sweep that fails is not worth failing a render over.
  }
}

/**
 * Checks that what the compositor wrote really is an MP4.
 *
 * A file that is empty, or that is not an MP4 at all, is a failure rather
 * than a finished render: the person should not be handed a broken file.
 */
async function isPlayableMp4(file: string): Promise<boolean> {
  const info = await stat(file).catch(() => null);
  if (!info || info.size < 16) return false;
  const handle = await open(file, "r").catch(() => null);
  if (!handle) return false;
  try {
    const head = Buffer.alloc(16);
    const { bytesRead } = await handle.read(head, 0, head.length, 0);
    if (bytesRead < head.length) return false;
    return head.subarray(4, 8).toString("latin1") === "ftyp";
  } finally {
    await handle.close().catch(() => undefined);
  }
}

export type RenderInput = {
  plan: unknown;
  files: { assetId: string; name: string; bytes: Buffer }[];
};

/**
 * Starts a render.
 *
 * The plan is written to the job's own folder and the media files are
 * written beside it under names this module picked, so nothing in the
 * request can point the compositor at a file it should not read.
 */
export async function startRender(input: RenderInput): Promise<ServerRenderJob> {
  await mkdir(ROOT, { recursive: true });
  await mkdir(HOLDING, { recursive: true });
  void sweepHolding();
  void sweepStaleJobs();

  const busy = Array.from(jobs.values()).filter(
    (job) => job.state === "queued" || job.state === "running",
  ).length;
  if (busy >= MAX_CONCURRENT_RENDERS) {
    throw new RenderBusyError();
  }

  const id = `render_${now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  const dir = path.join(ROOT, id);
  await mkdir(dir, { recursive: true });

  const job: Job = {
    id,
    state: "queued",
    progress: null,
    error: null,
    createdAt: now(),
    startedAt: null,
    finishedAt: null,
    bytes: null,
    duration: null,
    child: null,
    dir,
    output: null,
  };
  jobs.set(id, job);

  const plan = { ...(input.plan as Record<string, unknown>) };
  const media: Record<string, string> = {};

  let index = 0;
  for (const file of input.files) {
    const stored = `input_${index}${safeExtension(file.name)}`;
    index += 1;
    await writeFile(path.join(dir, stored), file.bytes);
    media[file.assetId] = stored;
  }
  plan.media = media;

  const planPath = path.join(dir, "plan.json");
  await writeFile(planPath, JSON.stringify(plan), "utf8");

  const outputPath = path.join(dir, "output.mp4");

  const child = spawn(
    PYTHON,
    [
      "-m",
      "genyx.render",
      "--plan",
      planPath,
      "--out",
      outputPath,
      "--base-dir",
      dir,
    ],
    { cwd: PROJECT_ROOT },
  );
  job.child = child;
  job.state = "running";
  job.startedAt = now();

  const timer = setTimeout(() => {
    if (job.state === "running" || job.state === "queued") {
      finish(job, "failed", "The render took too long and was stopped.");
      child.kill("SIGKILL");
    }
  }, MAX_RENDER_SECONDS * 1000);
  timer.unref?.();

  let buffer = "";
  child.stdout?.on("data", (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let payload: Record<string, unknown>;
      try {
        payload = JSON.parse(trimmed) as Record<string, unknown>;
      } catch {
        continue;
      }
      if (typeof payload.progress === "number") {
        job.progress = Math.min(1, Math.max(0, payload.progress));
      }
      if (payload.done === true) {
        job.duration = typeof payload.duration === "number" ? payload.duration : null;
      }
      if (typeof payload.error === "string") {
        job.error = payload.error;
      }
    }
  });

  child.stderr?.on("data", (chunk) => {
    // The detail can name server paths, so it goes to the log, not to the
    // browser.
    console.error("[genyx:render]", chunk.toString().trim());
  });

  child.on("error", () => {
    finish(job, "failed", "The render could not be started on this machine.");
  });

  child.on("close", (code) => {
    if (job.state === "cancelled" || job.state === "failed") {
      void rm(dir, { recursive: true, force: true });
      return;
    }
    if (code !== 0) {
      finish(
        job,
        "failed",
        job.error ?? "The render did not finish. Check the studio's log for details.",
      );
      void rm(dir, { recursive: true, force: true });
      return;
    }
    const held = path.join(HOLDING, `${job.id}.mp4`);
    void (async () => {
      try {
        if (!(await isPlayableMp4(outputPath))) {
          finish(job, "failed", "The render did not produce a usable video file.");
          await rm(dir, { recursive: true, force: true }).catch(() => undefined);
          return;
        }
        await rename(outputPath, held);
        job.output = held;
        const info = await stat(held);
        job.bytes = info.size;
        finish(job, "completed", null);
        // The record is written down, so a server that restarts can still
        // answer for this render.
        await writeFile(
          metadataPath(job.id),
          JSON.stringify({
            ...viewOf(job),
            output: path.basename(held),
          }),
          "utf8",
        ).catch(() => undefined);
      } catch {
        finish(job, "failed", "The finished file could not be kept.");
      } finally {
        await rm(dir, { recursive: true, force: true }).catch(() => undefined);
      }
    })();
  });

  return (await getRenderJob(id))!;
}

function finish(job: Job, state: ServerRenderState, error: string | null) {
  if (job.state === "cancelled" || job.state === "completed") return;
  job.state = state;
  job.error = error;
  job.finishedAt = now();
  if (state === "completed") job.progress = 1;
  job.child = null;
}

/** Stops a render and removes everything it had written. */
export async function cancelRenderJob(id: string): Promise<boolean> {
  const job = jobs.get(id);
  if (!job) return false;
  if (job.state === "completed" || job.state === "failed" || job.state === "cancelled") {
    return false;
  }
  job.state = "cancelled";
  job.finishedAt = now();
  job.child?.kill("SIGTERM");
  const child = job.child;
  if (child) {
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        child.kill("SIGKILL");
        resolve();
      }, 2000);
      timer.unref?.();
      child.once("close", () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
  await rm(job.dir, { recursive: true, force: true }).catch(() => undefined);
  return true;
}

/** The finished file, if the job produced one. */
export async function readRenderOutput(id: string): Promise<Buffer | null> {
  const job = jobs.get(id);
  if (!job || job.state !== "completed" || !job.output) return null;
  return readFile(job.output).catch(() => null);
}

/** Forgets finished jobs and the files they produced. */
export async function clearRenderJobs(): Promise<void> {
  for (const job of jobs.values()) {
    if (job.state === "running" || job.state === "queued") continue;
    if (job.output) await rm(job.output, { force: true }).catch(() => undefined);
    await rm(metadataPath(job.id), { force: true }).catch(() => undefined);
    await rm(job.dir, { recursive: true, force: true }).catch(() => undefined);
  }
  jobs.clear();
}
