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
 * Runs the GENYX Vision sampler and streams the resulting video back.
 *
 * GENYX Vision wraps a pretrained open-weight video foundation (Wan2.1 by
 * default). The Python side owns the model paths, the offload strategy and
 * the licence reporting.
 */
export async function POST(request: Request) {
  let body: {
    prompt?: string;
    steps?: number;
    guidance?: number;
    seed?: number;
    preset?: string;
    adapter?: string;
    quality?: string;
    negativePrompt?: string;
    image?: string;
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

  const steps = Math.min(Math.max(Number(body.steps) || 30, 4), 100);
  const guidance = Math.min(Math.max(Number(body.guidance) || 5, 1), 15);
  const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : 0;
  const preset = String(body.preset || "wan-1.3b-t2v");
  const adapter = body.adapter?.trim() || undefined;
  const quality = String(body.quality || "standard");
  const negativePrompt = body.negativePrompt?.trim() || "";
  const image = body.image?.trim() || "";

  const stamp = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const outputPath = path.join(OUTPUT_DIR, `vision_${stamp}.mp4`);
  const reportPath = path.join(OUTPUT_DIR, `vision_${stamp}.json`);
  const imagePath = image ? path.join(OUTPUT_DIR, `vision_${stamp}_input.png`) : "";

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
      preset,
      adapter,
      quality,
      negativePrompt,
      image: image ? imagePath : undefined,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Sampling failed.";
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
      "X-Honey-Quality": String(report.quality ?? quality),
    };
    const effectivePrompt = report.effectivePrompt;
    if (typeof effectivePrompt === "string") {
      headers["X-Honey-Prompt"] = effectivePrompt;
    }
    const seconds = report.seconds;
    if (typeof seconds === "number") {
      headers["X-Honey-Seconds"] = seconds.toFixed(1);
    }

    return new Response(new Uint8Array(buffer), { status: 200, headers: withBrandHeaders(headers) });
  } catch {
    return NextResponse.json(
      { error: "The sampler did not produce a readable video file." },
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
  preset,
  adapter,
  quality,
  negativePrompt,
  image,
}: {
  prompt: string;
  outputPath: string;
  reportPath: string;
  steps: number;
  guidance: number;
  seed: number;
  preset: string;
  adapter?: string;
  quality: string;
  negativePrompt: string;
  image?: string;
}): Promise<void> {
  return new Promise((resolve, reject) => {
    const args = [
      "-m",
      "honey_vision.runner",
      "sample",
      "--prompt",
      prompt,
      "--output",
      outputPath,
      "--report",
      reportPath,
      "--preset",
      preset,
      "--steps",
      String(steps),
      "--guidance",
      String(guidance),
      "--seed",
      String(seed),
      "--quality",
      quality,
    ];
    if (negativePrompt) {
      args.push("--negative-prompt", negativePrompt);
    }
    if (adapter) {
      args.push("--adapter", adapter);
    }
    if (image) {
      args.push("--image", image);
    }

    const child = spawn("python3", args, {
      cwd: PROJECT_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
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
        reject(
          new Error(
            stderr.trim() || `The sampler exited with code ${code}.`,
          ),
        );
        return;
      }
      resolve();
    });
  });
}
