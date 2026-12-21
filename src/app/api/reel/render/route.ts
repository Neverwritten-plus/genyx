import { NextResponse } from "next/server";

import { withBrandHeaders } from "@/lib/brand-headers";
import { sniffMediaType } from "@/lib/reel/media-library";
import {
  MAX_FILES,
  MAX_FILE_BYTES,
  MAX_PLAN_BYTES,
  MAX_TOTAL_BYTES,
  RenderBusyError,
  cancelRenderJob,
  getRenderJob,
  readRenderOutput,
  startRender,
} from "@/lib/reel/server/render-service";

export const runtime = "nodejs";
export const maxDuration = 600;

function json(body: Record<string, unknown>, status: number, headers: Record<string, string> = {}) {
  return NextResponse.json(body, {
    status,
    headers: withBrandHeaders({
      "Cache-Control": "no-store",
      ...headers,
    }),
  });
}

function readPlanField(form: FormData): Record<string, unknown> | null {
  const raw = form.get("plan");
  if (typeof raw !== "string") return null;
  if (raw.length > MAX_PLAN_BYTES) return null;
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return null;
    }
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
}

/**
 * Checks the plan has something to render.
 *
 * An empty timeline is refused here rather than by the compositor, so the
 * person asking for a render is told plainly what is wrong.
 */
function planError(plan: Record<string, unknown>): string | null {
  const clips = plan.clips;
  if (!Array.isArray(clips)) {
    return "The render plan has no clip list.";
  }
  if (clips.length === 0) {
    return "There is nothing on the timeline to render.";
  }
  return null;
}

/**
 * Starts a render of the studio's timeline.
 *
 * The request carries a render plan and the media files the plan refers to.
 * The files are written into a folder of this module's choosing, and the
 * plan is rewritten to point at them, so nothing in the request can make
 * the compositor read a file it should not.
 */
export async function POST(request: Request) {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return json({ error: "Expected a multipart form." }, 400);
  }

  const plan = readPlanField(form);
  if (!plan) {
    return json({ error: "The render plan was missing or could not be read." }, 400);
  }

  const problem = planError(plan);
  if (problem) {
    return json({ error: problem }, 400);
  }

  const files: { assetId: string; name: string; bytes: Buffer }[] = [];
  let total = 0;

  for (const [field, value] of form.entries() as IterableIterator<
    [string, string | File]
  >) {
    if (!field.startsWith("media:")) continue;
    if (!(value instanceof File)) continue;
    const assetId = field.slice("media:".length);
    if (!assetId) continue;
    if (files.length >= MAX_FILES) {
      return json({ error: `A render can use at most ${MAX_FILES} media files.` }, 400);
    }
    if (value.size > MAX_FILE_BYTES) {
      return json({ error: "One of the files is larger than the render limit." }, 400);
    }
    total += value.size;
    if (total > MAX_TOTAL_BYTES) {
      return json({ error: "The files for this render are too large." }, 400);
    }

    const head = new Uint8Array(await value.slice(0, 64).arrayBuffer());
    const sniffed = sniffMediaType(head);
    if (!sniffed) {
      return json({ error: "One of the files is not media the studio can read." }, 400);
    }

    files.push({
      assetId,
      name: value.name || "media",
      bytes: Buffer.from(await value.arrayBuffer()),
    });
  }

  try {
    const job = await startRender({ plan, files });
    return json(
      { jobId: job.id, state: job.state },
      202,
      { "X-Genyx-Render-Job": job.id },
    );
  } catch (error) {
    if (error instanceof RenderBusyError) {
      return json({ error: error.message }, 429);
    }
    return json({ error: "The render could not be started." }, 500);
  }
}

/** The state of a render, and the finished file when there is one. */
export async function GET(request: Request) {
  const url = new URL(request.url);
  const id = url.searchParams.get("job") ?? "";
  if (!id) {
    return json({ error: "Which render?" }, 400);
  }

  const job = await getRenderJob(id);
  if (!job) {
    return json({ error: "That render is no longer known to the studio." }, 404);
  }

  if (url.searchParams.get("file") === "1") {
    if (job.state !== "completed") {
      return json({ error: "That render has not finished yet." }, 409);
    }
    const buffer = await readRenderOutput(id);
    if (!buffer) {
      return json({ error: "The finished file is no longer on the machine." }, 410);
    }
    return new Response(new Uint8Array(buffer), {
      status: 200,
      headers: withBrandHeaders({
        "Content-Type": "video/mp4",
        "Content-Length": String(buffer.byteLength),
        "Content-Disposition": `attachment; filename="genyx-render-${id}.mp4"`,
        "Cache-Control": "no-store",
        "X-Genyx-Render-Bytes": String(buffer.byteLength),
      }),
    });
  }

  return json(
    {
      jobId: job.id,
      state: job.state,
      progress: job.progress,
      error: job.error,
      bytes: job.bytes,
      duration: job.duration,
    },
    200,
    { "X-Genyx-Render-State": job.state },
  );
}

/** Stops a render and removes the files it had written. */
export async function DELETE(request: Request) {
  const url = new URL(request.url);
  const id = url.searchParams.get("job") ?? "";
  if (!id) {
    return json({ error: "Which render?" }, 400);
  }
  const cancelled = await cancelRenderJob(id);
  if (!cancelled) {
    return json({ error: "That render is not running." }, 409);
  }
  return json({ jobId: id, state: "cancelled" }, 200);
}
