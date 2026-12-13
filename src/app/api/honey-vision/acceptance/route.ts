import { NextResponse } from "next/server";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { findServerRoot } from "@/lib/server-root";

export const runtime = "nodejs";

const PROJECT_ROOT = findServerRoot();

/**
 * Reports whether a real GPU run has been accepted.
 *
 * The acceptance verdict is written by the Colab or Kaggle notebook, which
 * runs the criteria in `honey_vision/acceptance.py` against the artefacts the
 * session produced. This route only reads that verdict; it never invents one,
 * so an unverified engine reports as unverified rather than as working.
 */
export async function GET() {
  const candidates = [
    path.join(PROJECT_ROOT, "honey_vision", "outputs", "acceptance.json"),
    path.join(PROJECT_ROOT, "honey_vision", "outputs", "benchmark", "acceptance.json"),
  ];

  for (const candidate of candidates) {
    try {
      const raw = await readFile(candidate, "utf8");
      const parsed = JSON.parse(raw) as AcceptanceFile;
      return NextResponse.json({
        verified: true,
        source: path.relative(PROJECT_ROOT, candidate),
        ...parsed,
      });
    } catch {
      continue;
    }
  }

  const reports = await findReports();
  return NextResponse.json({
    verified: false,
    baseline: null,
    tuning: null,
    note:
      "No acceptance verdict yet. Run the Colab or Kaggle notebook and copy its outputs/acceptance.json into honey_vision/outputs/.",
    reports,
  });
}

interface Criterion {
  name: string;
  passed: boolean;
  detail: string;
  required: boolean;
}

interface Verdict {
  passed: boolean;
  criteria: Criterion[];
  metrics: Record<string, unknown>;
  failures: string[];
}

interface AcceptanceFile {
  baseline?: Verdict;
  tuning?: Verdict;
}

async function findReports(): Promise<string[]> {
  const directory = path.join(PROJECT_ROOT, "honey_vision", "outputs", "benchmark");
  try {
    const entries = await readdir(directory);
    return entries.filter((name) => name.endsWith("_report.json"));
  } catch {
    return [];
  }
}
