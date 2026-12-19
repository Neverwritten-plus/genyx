/** Where the GENYX python package lives on disk.
 *
 * The Next app can be started from the repository that holds the package or
 * from a workspace that has it as a subdirectory, and the routes have to work
 * in both. The root is found by looking for the package itself rather than
 * by assuming the working directory.
 */

import { existsSync } from "node:fs";
import path from "node:path";

/** The markers that identify the root of the GENYX repository. */
const MARKERS = [
  path.join("genyx", "runner.py"),
  path.join("genyx_vision", "runner.py"),
  // Legacy layout, still recognised so older checkouts keep working.
  path.join("honey", "runner.py"),
  path.join("honey_vision", "runner.py"),
];

/**
 * The directory the python package should be run from.
 *
 * It is the first candidate directory that actually holds the package, and
 * the working directory when none of them do, so the failure is reported by
 * python rather than by this function.
 */
export function findServerRoot(): string {
  const here = process.cwd();
  const candidates = [here, path.join(here, "honey")];

  for (const candidate of candidates) {
    if (MARKERS.some((marker) => existsSync(path.join(candidate, marker)))) {
      return candidate;
    }
  }

  return here;
}
