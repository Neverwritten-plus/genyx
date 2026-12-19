import { NextResponse } from "next/server";
import { spawn } from "node:child_process";
import { readFile, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { findServerRoot } from "@/lib/server-root";
import { withBrandHeaders } from "@/lib/brand-headers";

export const runtime = "nodejs";
export const maxDuration = 300;

const PROJECT_ROOT = findServerRoot();
const OUTPUT_DIR = path.join(PROJECT_ROOT, "honey", "samples");

/**
 * Runs the GENYX Python sampler and streams the resulting video back.
 * The browser studio remains the fast path; this is the real model.
 */
export async function POST(request: Request) {
  let body: {
    prompt?: string;
    steps?: number;
    guidance?: number;
    seed?: number;
    frames?: number;
    fps?: number;
    scale?: number;
    dialogue?: string;
    segments?: number;
    image?: string;
    strength?: number;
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

  const steps = Math.min(Math.max(Number(body.steps) || 50, 4), 200);
  const guidance = Math.min(Math.max(Number(body.guidance) || 3, 1), 10);
  const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : 0;
  const fps = Math.min(Math.max(Number(body.fps) || 12, 4), 30);
  const frames = Math.min(Math.max(Number(body.frames) || 32, 8), 64);
  const scale = Math.min(Math.max(Number(body.scale) || 4, 1), 8);
  const dialogue = (body.dialogue ?? "").trim();
  const segments = Math.min(Math.max(Number(body.segments) || 1, 1), 6);
  const strength = Math.min(Math.max(Number(body.strength) || 0.7, 0.05), 1);
  const image = (body.image ?? "").trim();

  const stamp = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const outputPath = path.join(OUTPUT_DIR, `api_${stamp}.mp4`);
  const imagePath = image ? path.join(OUTPUT_DIR, `api_${stamp}_input.png`) : "";

  if (image) {
    try {
      const payload = stripDataUrl(image);
      if (!payload || payload.length > 6 * 1024 * 1024) {
        return NextResponse.json(
          { error: "The image is too large. Use one under 4 MB." },
          { status: 400 },
        );
      }
      await writeFile(imagePath, Buffer.from(payload, "base64"));
    } catch {
      return NextResponse.json(
        { error: "The uploaded frame could not be read." },
        { status: 400 },
      );
    }
  }

  try {
    await runSampler({
      prompt,
      outputPath,
      steps,
      guidance,
      seed,
      frames,
      fps,
      scale,
      dialogue,
      segments,
      startImage: image ? imagePath : null,
      strength,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Sampling failed.";
    if (imagePath) await rm(imagePath, { force: true }).catch(() => undefined);
    return NextResponse.json({ error: message }, { status: 500 });
  }

  if (imagePath) await rm(imagePath, { force: true }).catch(() => undefined);

  try {
    const [buffer, info] = await Promise.all([
      readFile(outputPath),
      stat(outputPath),
    ]);

    // The gate report is written next to the video by the runner. It says
    // what was checked, so the studio can show it rather than assert that
    // the clip is good.
    const gate = await readFile(
      outputPath.replace(/\.mp4$/, ".gate.json"),
      "utf8",
    )
      .then((text) => JSON.parse(text) as Record<string, unknown>)
      .catch(() => null);

    const voice = await readFile(
      outputPath.replace(/\.mp4$/, ".voice.json"),
      "utf8",
    )
      .then((text) => JSON.parse(text) as Record<string, unknown>)
      .catch(() => null);

    // The response owns the bytes now, so the temporary file can go.
    await rm(outputPath, { force: true }).catch(() => undefined);
    await rm(outputPath.replace(/\.mp4$/, ".gate.json"), { force: true }).catch(
      () => undefined,
    );
    await rm(outputPath.replace(/\.mp4$/, ".voice.json"), { force: true }).catch(
      () => undefined,
    );

    const headers: Record<string, string> = {
      "Content-Type": "video/mp4",
      "Content-Length": String(info.size),
      "Cache-Control": "no-store",
      "X-Honey-Bytes": String(info.size),
    };
    if (gate) {
      headers["X-Honey-Gate"] = gate.passed ? "passed" : "failed";
      headers["X-Honey-Checks"] = String(
        (gate.checks as unknown[] | undefined)?.length ?? 0,
      );
    }
    if (voice) {
      headers["X-Honey-Speech"] = String(voice.speech_seconds ?? 0);
      headers["X-Honey-Lip-Sync"] = String(voice.lip_sync ?? "");
    }

    return new Response(new Uint8Array(buffer), { status: 200, headers: withBrandHeaders(headers) });
  } catch {
    return NextResponse.json(
      { error: "The sampler did not produce a readable video file." },
      { status: 500 },
    );
  }
}

function runSampler({
  prompt,
  outputPath,
  steps,
  guidance,
  seed,
  frames,
  fps,
  scale,
  dialogue,
  segments,
  startImage,
  strength,
}: {
  prompt: string;
  outputPath: string;
  steps: number;
  guidance: number;
  seed: number;
  frames: number;
  fps: number;
  scale: number;
  dialogue: string;
  segments: number;
  startImage: string | null;
  strength: number;
}): Promise<void> {
  return new Promise((resolve, reject) => {
    const args = [
      "-m",
      "honey.runner",
      "sample",
      "--prompt",
      prompt,
      "--output",
      outputPath,
      "--steps",
      String(steps),
      "--guidance",
      String(guidance),
      "--seed",
      String(seed),
      "--frames",
      String(frames),
      "--fps",
      String(fps),
      "--scale",
      String(scale),
      "--segments",
      String(segments),
    ];

    if (dialogue) {
      args.push("--dialogue", dialogue);
    }

    if (startImage) {
      args.push("--start-image", startImage, "--strength", String(strength));
    }

    const child = spawn(
      "python3",
      args,
      { cwd: PROJECT_ROOT, stdio: ["ignore", "pipe", "pipe"] },
    );

    let stderr = "";
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
      if (stderr.length > 8000) stderr = stderr.slice(-8000);
    });

    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error("Sampling timed out. Try fewer steps."));
    }, 290_000);

    child.on("error", (error) => {
      clearTimeout(timer);
      reject(
        new Error(
          `Could not start the Python sampler (${error.message}). Is python3 with the GENYX dependencies installed?`,
        ),
      );
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(stderr.trim() || `Sampler exited with code ${code}.`));
      }
    });
  });
}

/**
 * Turns a data URL into the base64 payload.
 *
 * The studio sends the frame inline so there is no second request and no
 * temporary upload endpoint; the prefix is dropped here.
 */
function stripDataUrl(value: string): string {
  const marker = value.indexOf("base64,");
  return marker >= 0 ? value.slice(marker + "base64,".length) : value;
}
