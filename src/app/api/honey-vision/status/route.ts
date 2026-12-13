import { NextResponse } from "next/server";
import { spawn } from "node:child_process";
import { findServerRoot } from "@/lib/server-root";

export const runtime = "nodejs";

const PROJECT_ROOT = findServerRoot();

/**
 * Reports whether HONEY Vision can run on this machine: a CUDA GPU and a
 * local copy of the foundation weights. The Python side owns both, so ask it
 * rather than duplicating that knowledge here.
 */
export async function GET() {
  const result = await runStatus();

  if (!result.ok) {
    return NextResponse.json(
      {
        ready: false,
        modelInstalled: false,
        cuda: false,
        error: result.error,
      },
      { status: 200 },
    );
  }

  return NextResponse.json(result.value);
}

function runStatus(): Promise<
  | { ok: true; value: Record<string, unknown> }
  | { ok: false; error: string }
> {
  return new Promise((resolve) => {
    const child = spawn(
      "python3",
      ["-m", "honey_vision.runner", "status"],
      { cwd: PROJECT_ROOT, stdio: ["ignore", "pipe", "pipe"] },
    );

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
    });

    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      resolve({ ok: false, error: "The status check timed out." });
    }, 30_000);

    child.on("error", (error) => {
      clearTimeout(timer);
      resolve({ ok: false, error: `Could not run python3 (${error.message}).` });
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        resolve({
          ok: false,
          error: stderr.trim() || `Status check exited with code ${code}.`,
        });
        return;
      }

      try {
        resolve({ ok: true, value: JSON.parse(stdout) });
      } catch {
        resolve({ ok: false, error: "The status check returned invalid JSON." });
      }
    });
  });
}
