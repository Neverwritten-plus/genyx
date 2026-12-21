import { NextResponse } from "next/server";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { homedir } from "node:os";
import { withBrandHeaders } from "@/lib/brand-headers";
import { UnsafeTargetError, safeFetch } from "@/lib/server/safe-fetch";

export const runtime = "nodejs";
export const maxDuration = 900;

/**
 * Talks to a Colab GPU the user is running.
 *
 * Cloudflare's edge closes a request that produces no response for 100
 * seconds, so generation cannot be a blocking call. The worker therefore
 * exposes a job: `POST /v1/jobs` returns at once, `GET /v1/jobs/<id>` is
 * polled, and `GET /v1/jobs/<id>/clip` returns the MP4. This route mirrors
 * that shape so every request the browser makes is short.
 *
 *   POST            { prompt, url, ... }  -> { jobId, url }
 *   GET  ?url=&job=          -> { status, error, ... }
 *   GET  ?url=&job=&clip=1   -> the MP4 itself
 *   GET  ?url=               -> { reachable, device, ... } health probe
 */
const CACHE_FILE = path.join(homedir(), ".cache", "honey", "colab.json");
const MAX_BYTES = 200 * 1024 * 1024;

async function resolveUrl(candidate: string): Promise<string> {
  if (candidate) return candidate.trim();
  const colabUrl = process.env.GENYX_COLAB_URL || process.env.HONEY_COLAB_URL;
  if (colabUrl) return colabUrl.trim();
  try {
    const raw = await readFile(CACHE_FILE, "utf8");
    return String((JSON.parse(raw) as { url?: string }).url ?? "").trim();
  } catch {
    return "";
  }
}

function base(url: string) {
  return url.replace(/\/$/, "");
}

const TRANSIENT_STATUS = new Set([502, 503, 504]);

/**
 * Asks the worker something, over a URL that has been checked.
 *
 * The URL comes from the browser, so it is put through the same checks every
 * time: only http and https, and only a host whose addresses are on the
 * public internet. A worker running on the developer's own machine can still
 * be used by setting `GENYX_ALLOW_PRIVATE_TARGETS=1`.
 */
async function fetchWorker(
  target: string,
  init: { method?: string; headers?: Record<string, string>; body?: BodyInit } = {},
  timeoutMs = 30_000,
): Promise<Response> {
  return safeFetch(target, {
    method: init.method ?? "GET",
    headers: init.headers,
    body: init.body ?? null,
    timeoutMs,
  });
}

async function fetchWithRetry(
  target: string,
  init: RequestInit,
  attempts = 3,
  pauseMs = 1500,
): Promise<Response> {
  let lastError: unknown = null;
  let lastResponse: Response | null = null;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      const response = await fetchWorker(
        target,
        {
          method: init.method,
          headers: init.headers as Record<string, string> | undefined,
          body: init.body as BodyInit | undefined,
        },
        45_000,
      );
      if (!TRANSIENT_STATUS.has(response.status)) return response;
      lastResponse = response;
    } catch (error) {
      lastError = error;
    }
    if (attempt < attempts - 1) {
      await new Promise((resolve) => setTimeout(resolve, pauseMs));
    }
  }
  if (lastResponse) return lastResponse;
  throw lastError;
}

async function remember(url: string) {
  await mkdir(path.dirname(CACHE_FILE), { recursive: true }).catch(() => undefined);
  await writeFile(CACHE_FILE, JSON.stringify({ url, at: Date.now() })).catch(
    () => undefined,
  );
}

export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const url = await resolveUrl(params.get("url") ?? "");
  if (!url) {
    return NextResponse.json(
      {
        reachable: false,
        error:
          "No Colab worker URL set. Run the Colab notebook and paste the tunnel URL in.",
      },
      { status: 200 },
    );
  }

  const jobId = params.get("job");

  if (jobId) {
    const clip = params.get("clip") === "1";
    let response: Response;
    try {
      response = await fetchWithRetry(
        `${base(url)}/v1/jobs/${encodeURIComponent(jobId)}${clip ? "/clip" : ""}`,
        { signal: AbortSignal.timeout(45_000), cache: "no-store" },
      );
    } catch (error) {
      if (error instanceof UnsafeTargetError) {
        return NextResponse.json({ error: error.message }, { status: 400 });
      }
      return NextResponse.json(
        {
          error: `Could not reach the worker: ${
            error instanceof Error ? error.message : "unknown error"
          }. The Colab session or its tunnel may have dropped — check the notebook.`,
        },
        { status: 502 },
      );
    }

    if (clip) {
      if (response.status !== 200) {
        const detail = await response
          .json()
          .then((data: { error?: string; status?: string }) => data)
          .catch(() => null);
        return NextResponse.json(
          { error: detail?.error || "The clip is not ready.", status: detail?.status },
          { status: response.status === 409 ? 202 : 502 },
        );
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      if (buffer.byteLength === 0 || buffer.byteLength > MAX_BYTES) {
        return NextResponse.json(
          { error: "The worker returned an unusable clip." },
          { status: 502 },
        );
      }
      await remember(url);
      const headers: Record<string, string> = {
        "Content-Type": response.headers.get("Content-Type") || "video/mp4",
        "Content-Length": String(buffer.byteLength),
        "Cache-Control": "no-store",
        "X-Honey-Bytes": String(buffer.byteLength),
        "X-Honey-Where":
          response.headers.get("X-Honey-Where") || "Colab GPU, upstream open weights",
      };
      const model = response.headers.get("X-Honey-Model");
      if (model) headers["X-Honey-Model"] = model;
      const effective = response.headers.get("X-Honey-Prompt");
      if (effective) headers["X-Honey-Prompt"] = effective;
      return new Response(new Uint8Array(buffer), { status: 200, headers: withBrandHeaders(headers) });
    }

    if (!response.ok) {
      const detail = await response
        .json()
        .then((data: { error?: string }) => data.error)
        .catch(() => null);
      return NextResponse.json(
        { error: detail || `The worker returned ${response.status}.` },
        { status: 502 },
      );
    }
    const data = (await response.json()) as Record<string, unknown>;
    return NextResponse.json({ reachable: true, url, ...data });
  }

  try {
    const response = await fetchWorker(
      `${base(url)}/health`,
      {},
      10_000,
    );
    if (!response.ok) {
      return NextResponse.json(
        { reachable: false, url, error: `The worker returned ${response.status}.` },
        { status: 200 },
      );
    }
    const data = (await response.json()) as Record<string, unknown>;
    return NextResponse.json({ reachable: true, url, ...data });
  } catch (error) {
    if (error instanceof UnsafeTargetError) {
      return NextResponse.json(
        { reachable: false, url, error: error.message },
        { status: 200 },
      );
    }
    return NextResponse.json(
      {
        reachable: false,
        url,
        error: `The worker did not answer: ${
          error instanceof Error ? error.message : "unknown error"
        }`,
      },
      { status: 200 },
    );
  }
}

export async function POST(request: Request) {
  let body: {
    prompt?: string;
    negativePrompt?: string;
    steps?: number;
    guidance?: number;
    seed?: number;
    quality?: string;
    image?: string;
    url?: string;
    width?: number;
    height?: number;
    frames?: number;
    fps?: number;
  };

  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const prompt = (body.prompt ?? "").trim();
  if (!prompt) {
    return NextResponse.json({ error: "Write a prompt first." }, { status: 400 });
  }

  const url = await resolveUrl(String(body.url ?? ""));
  if (!url) {
    return NextResponse.json(
      {
        error:
          "No Colab worker URL set. Run the Colab notebook and paste the tunnel URL in.",
      },
      { status: 400 },
    );
  }

  const payload = {
    prompt,
    negative_prompt: body.negativePrompt?.trim() || "",
    width: Math.min(Math.max(Number(body.width) || 832, 64), 1920),
    height: Math.min(Math.max(Number(body.height) || 480, 64), 1920),
    num_frames: Math.min(Math.max(Number(body.frames) || 49, 5), 121),
    steps: Math.min(Math.max(Number(body.steps) || 30, 4), 100),
    guidance: Math.min(Math.max(Number(body.guidance) || 5, 1), 15),
    seed: Number.isFinite(Number(body.seed)) ? Number(body.seed) : 0,
    quality: String(body.quality || "standard"),
    fps: Math.min(Math.max(Number(body.fps) || 16, 4), 30),
    image: body.image && body.image.startsWith("data:") ? body.image : undefined,
    measure: false,
  };

  let response: Response;
  try {
    response = await fetchWorker(
      `${base(url)}/v1/jobs`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      30_000,
    );
  } catch (error) {
    if (error instanceof UnsafeTargetError) {
      return NextResponse.json({ error: error.message }, { status: 400 });
    }
    return NextResponse.json(
      {
        error: `Could not reach the Colab worker: ${
          error instanceof Error ? error.message : "unknown error"
        }`,
      },
      { status: 502 },
    );
  }

  if (!response.ok) {
    const detail = await response
      .json()
      .then((data: { error?: string }) => data.error)
      .catch(() => null);
    return NextResponse.json(
      { error: detail || `The worker returned ${response.status}.` },
      { status: 502 },
    );
  }

  const data = (await response.json()) as { job_id?: string; status?: string };
  if (!data.job_id) {
    return NextResponse.json(
      { error: "The worker did not return a job id. Update the notebook." },
      { status: 502 },
    );
  }
  await remember(url);
  return NextResponse.json({ jobId: data.job_id, url, status: data.status ?? "running" });
}