import { NextResponse } from "next/server";
import { spawn } from "node:child_process";
import { readFile, mkdir, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { findServerRoot } from "@/lib/server-root";
import { withBrandHeaders } from "@/lib/brand-headers";

export const runtime = "nodejs";
export const maxDuration = 900;

const PROJECT_ROOT = findServerRoot();
const OUTPUT_DIR = path.join(PROJECT_ROOT, "honey_vision", "outputs");

/** The largest starting frame that is accepted, as base64 characters. */
const MAX_IMAGE_CHARS = 7_000_000;

/**
 * Generates a clip on a free GPU Space.
 *
 * GENYX Vision needs a CUDA GPU. When the machine has none, the foundation
 * model is still reachable: a Hugging Face ZeroGPU Space serves it over HTTP
 * and needs no account to be called. The clip this returns was produced on
 * that Space, and the response says so, because a clip that cannot say where
 * it ran is not evidence.
 */
export async function POST(request: Request) {
  let body: {
    prompt?: string;
    steps?: number;
    guidance?: number;
    seed?: number;
    space?: string;
    negativePrompt?: string;
    image?: string;
    token?: string;
    quality?: string;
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

  const steps = Math.min(Math.max(Number(body.steps) || 20, 4), 50);
  const guidance = Math.min(Math.max(Number(body.guidance) || 0, 0), 15);
  const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : 0;
  const space = String(body.space || "").trim() || undefined;
  const negativePrompt = body.negativePrompt?.trim() || "";
  const image = body.image?.trim() || "";
  const token = String(body.token || "").trim();
  // The quality name is passed through to the second pass that runs over
  // the clip when it comes back, so a free GPU clip is finished the same
  // way a local one is.
  const quality = String(body.quality || "").trim() || "standard";

  const stamp = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const outputPath = path.join(OUTPUT_DIR, `space_${stamp}.mp4`);
  const reportPath = path.join(OUTPUT_DIR, `space_${stamp}.json`);
  const imagePath = image ? path.join(OUTPUT_DIR, `space_${stamp}_input.png`) : "";

  try {
    if (image) {
      const payload = stripDataUrl(image);
      if (payload.length > MAX_IMAGE_CHARS) {
        return NextResponse.json(
          { error: "The image is too large. Use one under 5 MB." },
          { status: 400 },
        );
      }
      await mkdir(OUTPUT_DIR, { recursive: true });
      await writeFile(imagePath, Buffer.from(payload, "base64"));
    }

    await runSampler({
      prompt,
      outputPath,
      reportPath,
      steps,
      guidance,
      seed,
      space,
      negativePrompt,
      image: image ? imagePath : undefined,
      token,
      quality,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Generation failed.";
    await rm(imagePath, { force: true }).catch(() => undefined);
    return NextResponse.json({ error: message }, { status: 500 });
  }

  try {
    const [buffer, info] = await Promise.all([
      readFile(outputPath),
      stat(outputPath),
    ]);

    const report = await readFile(reportPath, "utf8")
      .then((text) => JSON.parse(text) as Record<string, unknown>)
      .catch(() => ({}) as Record<string, unknown>);

    await rm(outputPath, { force: true }).catch(() => undefined);
    await rm(reportPath, { force: true }).catch(() => undefined);
    await rm(imagePath, { force: true }).catch(() => undefined);

    const headers: Record<string, string> = {
      "Content-Type": "video/mp4",
      "Content-Length": String(info.size),
      "Cache-Control": "no-store",
      "X-Honey-Bytes": String(info.size),
      "X-Honey-Where": String(report.space ?? "a free GPU Space"),
    };
    const seconds = report.seconds;
    if (typeof seconds === "number") {
      headers["X-Honey-Seconds"] = seconds.toFixed(1);
    }

    return new Response(new Uint8Array(buffer), { status: 200, headers: withBrandHeaders(headers) });
  } catch {
    return NextResponse.json(
      { error: "The Space did not produce a readable video file." },
      { status: 500 },
    );
  }
}

function stripDataUrl(value: string): string {
  const comma = value.indexOf(",");
  return comma === -1 ? value : value.slice(comma + 1);
}

function runSampler({
  prompt,
  outputPath,
  reportPath,
  steps,
  guidance,
  seed,
  space,
  negativePrompt,
  image,
  token,
  quality,
}: {
  prompt: string;
  outputPath: string;
  reportPath: string;
  steps: number;
  guidance: number;
  seed: number;
  space?: string;
  negativePrompt: string;
  image?: string;
  token?: string;
  quality: string;
}): Promise<void> {
  return new Promise((resolve, reject) => {
    const args = [
      "-m",
      "honey_vision.space_generate",
      "--prompt",
      prompt,
      "--output",
      outputPath,
      "--report",
      reportPath,
      "--steps",
      String(steps),
      "--guidance",
      String(guidance),
      "--seed",
      String(seed),
    ];
    if (space) {
      args.push("--space", space);
    }
    if (negativePrompt) {
      args.push("--negative-prompt", negativePrompt);
    }
    if (image) {
      args.push("--start-image", image);
    }
    args.push("--quality", quality);

    // The token is passed in the environment and never on the command line,
    // because a command line is visible to every process on the machine. It
    // lives exactly as long as this run.
    const env = { ...process.env };
    if (token) {
      env.HONEY_RUN_TOKEN = token;
    }

    const child = spawn("python3", args, {
      cwd: PROJECT_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
      env,
    });

    let stderr = "";
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
      if (stderr.length > 8000) stderr = stderr.slice(-8000);
    });

    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error("Generation timed out. Try fewer steps."));
    }, 15 * 60 * 1000);

    child.on("error", (error) => {
      clearTimeout(timer);
      reject(new Error(`Could not start the sampler (${error.message}).`));
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        reject(new Error(readableError(stderr, code)));
        return;
      }
      resolve();
    });
  });
}

/**
 * The reason a run failed, in one line.
 *
 * The Python side prints the reason on its own line and nothing else, but a
 * traceback can still be in the stream, so the last line that says something
 * is used and the rest is dropped.
 */
function readableError(stderr: string, code: number | null): string {
  const lines = stderr
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  const message = lines
    .filter((line) => !line.startsWith("Traceback") && !line.startsWith('File "'))
    .filter((line) => !line.startsWith(" ") && !line.startsWith("During handling"))
    .pop();

  if (message) {
    return message.replace(/^\[(?:genyx|honey)-vision\]\s*/, "");
  }
  return `The free GPU run exited with code ${code}.`;
}
