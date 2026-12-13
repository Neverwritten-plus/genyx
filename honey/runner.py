"""Command line entry point the Next.js API route talks to.

The web app knows nothing about where checkpoints live or how the sampler is
invoked; it calls `python -m honey.runner` and receives either a JSON status
document or a sampled video path.

    python -m honey.runner status
    python -m honey.runner sample --prompt "a bouncing ball" --output out.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_vae() -> Path:
    """Where the autoencoder checkpoint is expected to be.

    The path is resolved when it is asked for rather than when the module is
    imported, because the root of the repository is not known until then in
    some setups, and a path computed too early points at the wrong place.
    """

    return PROJECT_ROOT / "honey" / "checkpoints" / "vae_last.pt"


def unet_candidates() -> tuple[Path, ...]:
    """The places a diffusion checkpoint is looked for, newest first."""

    return (
        PROJECT_ROOT / "honey" / "checkpoints" / "cpu_base" / "diffusion_last.pt",
        PROJECT_ROOT / "honey" / "checkpoints" / "diffusion_last.pt",
    )


DEFAULT_VAE = default_vae()
UNET_CANDIDATES = unet_candidates()


def resolve_unet() -> Path:
    """Prefer the newest preset checkpoint, fall back to the flat one."""

    candidates = unet_candidates()
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def training_progress() -> dict:
    """How far each training stage has got, read from its own log.

    The stages write a JSON line every few steps. Reading the last one says
    how far the run has got without asking the trainer, which is not running
    while the web app is being served.
    """

    progress: dict[str, dict] = {}
    now = time.time()
    for stage, name in (("vae", "vae_train.jsonl"), ("diffusion", "diffusion_train.jsonl")):
        path = PROJECT_ROOT / "honey" / "checkpoints" / name
        entry: dict[str, object] = {"running": False, "step": 0, "loss": None}
        if path.exists():
            try:
                lines = path.read_text().strip().splitlines()
                if lines:
                    last = json.loads(lines[-1])
                    entry["step"] = int(last.get("step", 0))
                    loss = last.get("loss")
                    entry["loss"] = float(loss) if isinstance(loss, (int, float)) else None
                    entry["elapsed"] = last.get("elapsed")
                # A log that was touched moments ago belongs to a run that is
                # still going on.
                entry["running"] = (now - path.stat().st_mtime) < 120
            except (OSError, ValueError):
                pass
        progress[stage] = entry

    return progress


def status() -> dict:
    """JSON-serialisable description of the local HONEY installation."""

    vae_ready = default_vae().exists()
    unet = resolve_unet()
    unet_ready = unet.exists()
    return {
        "ready": vae_ready and unet_ready,
        "vaeCheckpoint": vae_ready,
        "diffusionCheckpoint": unet_ready,
        "diffusionCheckpointPath": str(unet),
        "projectRoot": str(PROJECT_ROOT),
        "training": training_progress(),
    }


def sample(
    prompt: str,
    output: Path,
    steps: int = 50,
    guidance: float = 3.0,
    seed: int = 0,
    device: str = "auto",
    vae: Path | None = None,
    unet: Path | None = None,
    frames: int | None = None,
    fps: int = 8,
    scale: int = 1,
    timeout: float = 1800.0,
) -> Path:
    """Run a text-to-video sample and return the written video path."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if vae is None:
        vae = default_vae()
    if unet is None:
        unet = resolve_unet()

    cmd = [
        sys.executable,
        "-m",
        "honey.sample",
        "--prompt",
        prompt,
        "--output",
        str(output),
        "--steps",
        str(steps),
        "--guidance",
        str(guidance),
        "--seed",
        str(seed),
        "--device",
        device,
        "--fps",
        str(fps),
        "--scale",
        str(scale),
        # The checkpoints are resolved here rather than left to the sampler,
        # so the sampler is given the file that was actually found.
        "--vae",
        str(vae),
        "--unet",
        str(unet),
    ]

    if frames is not None:
        cmd += ["--frames", str(frames)]


    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "HONEY sampling failed:\n"
            + (result.stderr or "")[-4000:]
            + (("\nstdout:\n" + result.stdout[-2000:]) if result.stdout else "")
        )

    if not output.exists():
        candidates = sorted(output.parent.glob(f"{output.stem}*"))
        if not candidates:
            raise RuntimeError("HONEY reported success but wrote no video file.")
        output = candidates[0]

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="HONEY runtime helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="print the checkpoint status as JSON")

    sample_parser = subparsers.add_parser("sample", help="sample a video")
    sample_parser.add_argument("--prompt", required=True)
    sample_parser.add_argument("--output", required=True)
    sample_parser.add_argument("--steps", type=int, default=50)
    sample_parser.add_argument("--guidance", type=float, default=3.0)
    sample_parser.add_argument("--seed", type=int, default=0)
    sample_parser.add_argument("--device", default="auto")
    sample_parser.add_argument("--frames", type=int, default=None)
    sample_parser.add_argument("--fps", type=int, default=8)
    sample_parser.add_argument("--scale", type=int, default=1)

    args = parser.parse_args()

    if args.command == "status":
        print(json.dumps(status()))
        return

    path = sample(
        prompt=args.prompt,
        output=Path(args.output),
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        device=args.device,
        frames=args.frames,
        fps=args.fps,
        scale=args.scale,
    )
    print(path)


if __name__ == "__main__":
    main()
