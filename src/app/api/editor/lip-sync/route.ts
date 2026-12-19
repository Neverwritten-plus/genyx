import { NextResponse } from "next/server";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { findServerRoot } from "@/lib/server-root";
import { withBrandHeaders } from "@/lib/brand-headers";

export const runtime = "nodejs";
export const maxDuration = 600;

const PROJECT_ROOT = findServerRoot();
const PYTHON = process.env.GENYX_PYTHON || process.env.HONEY_PYTHON || "python3.11";
const MAX_BYTES = 48 * 1024 * 1024;

type LipReport = {
  frames?: number;
  fps?: number;
  speech_seconds?: number;
  speaking_frames?: number;
  moved_frames?: number;
  lip_sync?: string;
};

function run(args: string[]): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON, args, { cwd: PROJECT_ROOT });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ code: code ?? 1, stdout, stderr }));
  });
}

export async function POST(request: Request) {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return NextResponse.json({ error: "Expected a multipart form." }, { status: 400 });
  }

  const video = form.get("video");
  const audio = form.get("audio");
  if (!(video instanceof File) || !(audio instanceof File)) {
    return NextResponse.json(
      { error: "Add a video clip and a voice track first." },
      { status: 400 },
    );
  }
  if (video.size > MAX_BYTES || audio.size > MAX_BYTES) {
    return NextResponse.json(
      { error: "Each file must be under 48 MB." },
      { status: 400 },
    );
  }

  const strength = Math.min(
    Math.max(Number(form.get("strength")) || 0.35, 0.05),
    0.9,
  );
  const box = {
    top: Number(form.get("top")) || 0.3,
    right: Number(form.get("right")) || 0.6,
    bottom: Number(form.get("bottom")) || 0.7,
    left: Number(form.get("left")) || 0.95,
  };

  const dir = await mkdtemp(path.join(tmpdir(), "honey-lipsync-"));
  const videoPath = path.join(dir, "input.mp4");
  const audioPath = path.join(dir, "voice.wav");
  const outPath = path.join(dir, "output.mp4");

  try {
    await writeFile(videoPath, Buffer.from(await video.arrayBuffer()));
    await writeFile(audioPath, Buffer.from(await audio.arrayBuffer()));

    const result = await run([
      "-m",
      "honey.lipsync",
      "--video",
      videoPath,
      "--audio",
      audioPath,
      "--out",
      outPath,
      "--strength",
      String(strength),
      "--top",
      String(box.top),
      "--right",
      String(box.right),
      "--bottom",
      String(box.bottom),
      "--left",
      String(box.left),
    ]);

    if (result.code !== 0) {
      const message =
        result.stderr.trim().split("\n").filter(Boolean).slice(-1)[0] ||
        "Lip sync failed.";
      return NextResponse.json({ error: message }, { status: 500 });
    }

    let report: LipReport = {};
    try {
      const lines = result.stdout.trim().split("\n").filter(Boolean);
      report = JSON.parse(lines[lines.length - 1]) as LipReport;
    } catch {
      report = {};
    }

    const buffer = await readFile(outPath);
    return new Response(new Uint8Array(buffer), {
      status: 200,
      headers: withBrandHeaders({
        "Content-Type": "video/mp4",
        "Content-Length": String(buffer.byteLength),
        "Cache-Control": "no-store",
        "X-Honey-Lip-Sync": String(report.lip_sync ?? ""),
        "X-Honey-Speech": String(report.speech_seconds ?? 0),
        "X-Honey-Moved-Frames": String(report.moved_frames ?? 0),
        "X-Honey-Frames": String(report.frames ?? 0),
      }),
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Lip sync failed.";
    return NextResponse.json({ error: message }, { status: 500 });
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => undefined);
  }
}
