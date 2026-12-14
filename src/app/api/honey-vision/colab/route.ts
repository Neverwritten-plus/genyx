import { NextResponse } from "next/server";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { homedir } from "node:os";

export const runtime = "nodejs";
export const maxDuration = 900;

/**
 * Generates a clip on a Colab GPU the user is running.
 *
 * Colab has no inbound network, so the notebook publishes `honey_vision.api`
 * through a Cloudflare quick tunnel and hands the app that URL. This route is
 * a thin proxy: it forwards the prompt to the worker's `/v1/clip`, which
 * answers with the MP4 itself, and passes the worker's own labels back.
 *
 * The client may send the URL per request (the studio field) or leave it out,
 * in which case `HONEY_COLAB_URL` or the saved `~/.cache/honey/colab.json` is
 * used. Nothing here claims the clip came from a HONEY-trained model: the
 * worker reports the upstream model it ran.
 */
const CACHE_FILE = path.join(homedir(), ".cache", "honey", "colab.json");
const MAX_BYTES = 200 * 1024 * 1024;

async function resolveUrl(bodyUrl: string): Promise<string> {
  if (bodyUrl) return bodyUrl.trim();
  if (process.env.HONEY_COLAB_URL) return process.env.HONEY_COLAB_URL.trim();
  try {
    const raw = await readFile(CACHE_FILE, "utf8");
    return String((JSON.parse(raw) as { url?: string }).url ?? "").trim();
  } catch {
    return "";
  }
}

export async function GET(request: Request) {
  const requested = new URL(request.url).searchParams.get("url") ?? "";
  const url = await resolveUrl(requested);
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
  try {
    const response = await fetch(`${url.replace(/\/$/, "")}/health`, {
      signal: AbortSignal.timeout(10_000),
      cache: "no-store",
    });
    if (!response.ok) {
      return NextResponse.json(
        { reachable: false, url, error: `The worker returned ${response.status}.` },
        { status: 200 },
      );
    }
    const data = (await response.json()) as Record<string, unknown>;
    return NextResponse.json({ reachable: true, url, ...data });
  } catch (error) {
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
    // The worker measures in a second pass only when asked; the browser does
    // not need the numbers to play a clip.
    measure: false,
  };

  let response: Response;
  try {
    response = await fetch(`${url.replace(/\/$/, "")}/v1/clip`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(840_000),
      cache: "no-store",
    });
  } catch (error) {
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
      { error: detail || `The Colab worker returned ${response.status}.` },
      { status: 502 },
    );
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.byteLength === 0 || buffer.byteLength > MAX_BYTES) {
    return NextResponse.json(
      { error: "The worker returned an unusable clip." },
      { status: 502 },
    );
  }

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

  // Remember a URL that just worked so the next run does not need it again.
  await mkdir(path.dirname(CACHE_FILE), { recursive: true }).catch(() => undefined);
  await writeFile(CACHE_FILE, JSON.stringify({ url, at: Date.now() })).catch(
    () => undefined,
  );

  return new Response(new Uint8Array(buffer), { status: 200, headers });
}