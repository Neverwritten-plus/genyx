"""Report the state of the Kaggle kernels that are waiting for a GPU.

The work for Milestone 2 runs on Kaggle, and an account gets a small number
of GPU sessions at a time with a queue in front of them. So the useful
question is not "did it work" but "is it still waiting", and that should be
answerable without a browser and without guessing.

This script reads the state of each kernel with the official Kaggle command
line, which uses the API token in the environment:

    KAGGLE_API_TOKEN=<your token> python3 scripts/kaggle_status.py

It only reads. It never pushes a kernel, starts a run, or changes anything.

The token is expected in the environment, not in a file that is committed.
"""

from __future__ import annotations

import os
import subprocess
import sys

#: The kernels this project waits on.
KERNELS = (
    "honeyvisionmodel/honey-vision-lora",
    "honeyvisionmodel/genyx-vision-adapter-against-the-base-model",
    "honeyvisionmodel/honey-core-train",
)

#: The states that mean the work has not started yet.
WAITING = ("QUEUED", "PENDING", "SUBMITTED")


def run_kaggle(*args: str) -> tuple[int, str]:
    """Run a Kaggle command and return its exit code and output."""

    command = [sys.executable, "-m", "kaggle", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def state_of(kernel: str) -> str:
    """The kernel's state, or `UNKNOWN` when it cannot be read.

    Kaggle writes the state as `KernelWorkerStatus.QUEUED`, so the part after
    the dot is the state that matters.
    """

    code, output = run_kaggle("kernels", "status", kernel)
    if code != 0:
        return "UNKNOWN"
    for line in output.splitlines():
        if "status" in line and "." in line:
            return line.split(".")[-1].strip().strip('"')
    return "UNKNOWN"


def main() -> int:
    if not os.environ.get("KAGGLE_API_TOKEN"):
        print("Set KAGGLE_API_TOKEN first; the Kaggle command line reads it.")
        return 2

    waiting = 0
    for kernel in KERNELS:
        state = state_of(kernel)
        if state in WAITING:
            waiting += 1
        print(f"{kernel} is {state}")

    if waiting == len(KERNELS):
        print("All of them are still waiting for a GPU slot.")
    elif waiting:
        print(f"{waiting} of them are still waiting for a GPU slot.")
    else:
        print("None of them are waiting; check the outputs before anything else.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
