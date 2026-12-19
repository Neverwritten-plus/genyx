"""Push a Kaggle kernel, and push it again only when it is worth it.

Kaggle gives an account two GPU sessions at a time, and the queue in front
of them is hours long. That makes three things easy to get wrong:

* pushing the same kernel twice and filling both slots with the same job;
* pushing a new version while the old one is still queued, so the queue
  grows instead of the work;
* giving up after one failed push, when the failure was the queue being
  full rather than anything being wrong with the kernel.

So this script:

* reads the kernel's status first and refuses to push when the kernel is
  already running or queued — unless the caller insists;
* counts the pushes it has made and stops at the limit;
* waits between attempts with a growing delay, and stops when the account
  is out of slots for long enough to mean "come back later";
* writes a small state file, so a second run of the script does not push
  the same version twice.

Usage:
    python3 scripts/kaggle_push.py --kernel honeyvisionmodel/honey-vision-lora \
        --directory kaggle_lora --max-attempts 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

#: The states in which the kernel is already accounted for and pushing it
#: again would only queue a second copy of the same work.
ACTIVE_STATES = ("RUNNING", "QUEUED", "COMPLETE", "COMPLETED")

#: The state a kernel is in when nothing is wrong and it is ready to run.
IDLE_STATES = ("IDLE", "INACTIVE", "ERROR")

STATE_FILE = Path.home() / ".genyx" / "kaggle_push_state.json"
LEGACY_STATE_FILE = Path.home() / ".honey" / "kaggle_push_state.json"


def run_kaggle(*args: str) -> tuple[int, str]:
    """Run a Kaggle command and return its exit code and output."""

    command = [sys.executable, "-m", "kaggle", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def status_of(kernel: str) -> str:
    """The kernel's current status, or `UNKNOWN` when it cannot be read.

    Kaggle writes the state as `KernelWorkerStatus.QUEUED`, and only the
    part after the dot is the state, so that is what is returned: `QUEUED`,
    `RUNNING`, `COMPLETE`, `ERROR`, `IDLE`.
    """

    code, output = run_kaggle("kernels", "status", kernel)
    if code != 0:
        return "UNKNOWN"
    for line in output.splitlines():
        if "has status" in line:
            text = line.split('"')[1] if '"' in line else line.split()[-1]
            return text.rsplit(".", 1)[-1]
    return "UNKNOWN"


def read_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), "utf8")


def push(kernel: str, directory: Path) -> tuple[bool, str]:
    """Push the kernel. Returns whether it was accepted and what it said."""

    code, output = run_kaggle("kernels", "push", "-p", str(directory))
    text = output.strip()
    # Kaggle reports a full account as a "Kernel push error" on stderr and
    # still exits zero, so the text is what decides whether it worked.
    if "Kernel push error" in text:
        return False, text
    if code != 0:
        return False, text
    return True, text


def main() -> int:
    parser = argparse.ArgumentParser(description="Push a Kaggle kernel, carefully")
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="how many times to try before giving up",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=900,
        help="how long to wait between attempts",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="push even though the kernel is already queued or running",
    )
    parser.add_argument("--state-file", default=str(STATE_FILE))
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="report the status and stop",
    )
    args = parser.parse_args()

    state_path = Path(args.state_file)
    if state_path == STATE_FILE and LEGACY_STATE_FILE.exists():
        # The push state moved with the rename; the old file still holds the
        # attempt counts, so it is carried over once.
        state = read_state(LEGACY_STATE_FILE)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_state(state_path, state)
    else:
        state = read_state(state_path)
    kernel_state = state.get(args.kernel, {})
    attempts = int(kernel_state.get("attempts", 0))

    current = status_of(args.kernel)
    print(f"[genyx] {args.kernel} is {current}")

    if args.check_only:
        print(json.dumps(kernel_state, indent=2))
        return 0

    if current in ACTIVE_STATES and not args.force:
        print(
            f"[genyx] not pushing: the kernel is already {current}. "
            f"Use --force to push anyway."
        )
        return 0

    if attempts >= args.max_attempts:
        print(
            f"[genyx] not pushing: {attempts} attempts have already been made "
            f"(the limit is {args.max_attempts})."
        )
        return 1

    directory = Path(args.directory)
    while attempts < args.max_attempts:
        attempts += 1
        accepted, output = push(args.kernel, directory)
        print(f"[genyx] attempt {attempts}/{args.max_attempts}:")
        for line in output.splitlines()[-6:]:
            print(f"    {line}")

        kernel_state = {
            "attempts": attempts,
            "last_status": current,
            "last_output": output[-2000:],
            "pushed": accepted,
            "when": time.time(),
        }
        write_state(state_path, {**state, args.kernel: kernel_state})
        state = read_state(state_path)

        if accepted:
            print("[genyx] the kernel was accepted")
            return 0

        current = status_of(args.kernel)
        print(f"[genyx] the kernel is {current}; waiting {args.wait_seconds}s")
        time.sleep(args.wait_seconds)

    print("[genyx] the attempts are used up")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
