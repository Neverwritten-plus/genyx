"""Train HONEY on a free cloud GPU (Colab T4, Kaggle T4) without any budget.

The script runs the two stages in order and mirrors every checkpoint to
persistent storage (Google Drive on Colab, Kaggle datasets on Kaggle). That
mirror is what makes a free session usable: free GPU sessions are killed after
a few hours, so training always resumes from the last mirrored checkpoint
instead of starting over.

Usage (inside Colab, after cloning the repo):

    python3 -m honey.scripts.train_gpu \
        --drive /content/drive/MyDrive/honey \
        --vae-steps 20000 --diffusion-steps 100000

The same script works on Kaggle by pointing --drive at a writable directory
and copying it into a dataset afterwards.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def mirror(source: Path, destination: Path) -> None:
    """Copy a checkpoint file to the persistent location, ignoring failures."""

    if not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    try:
        shutil.copy2(source, tmp)
        tmp.replace(destination)
    except OSError as error:  # pragma: no cover - depends on the host
        print(f"[gpu] could not mirror {source.name}: {error}")


def run_training(command: list[str], checkpoint: Path, drive: Path, log: Path) -> None:
    """Run a trainer and keep mirroring its checkpoint to the drive."""

    if checkpoint.exists():
        mirror(checkpoint, drive / checkpoint.name)
        print(f"[gpu] resuming from {checkpoint}")

    process = subprocess.Popen(
        command, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    last_mirror = 0.0
    with log.open("a") as handle:
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            if "saved checkpoint" in line:
                mirror(checkpoint, drive / checkpoint.name)
            last_mirror = time.time()
    return_code = process.wait()
    if return_code != 0:
        raise SystemExit(f"[gpu] training failed with exit code {return_code}")
    mirror(checkpoint, drive / checkpoint.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HONEY on a cloud GPU")
    parser.add_argument("--drive", default="", help="persistent directory for checkpoints")
    parser.add_argument("--preset", default="gpu_colab")
    parser.add_argument("--vae-steps", type=int, default=20000)
    parser.add_argument("--diffusion-steps", type=int, default=100000)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vae-out", default="honey/checkpoints/gpu_vae")
    parser.add_argument("--diffusion-out", default="honey/checkpoints/gpu_base")
    parser.add_argument("--skip-vae", action="store_true")
    parser.add_argument("--skip-diffusion", action="store_true")
    parser.add_argument("--sample", default="a person playing guitar")
    args = parser.parse_args()

    drive = Path(args.drive) if args.drive else None
    vae_dir = PROJECT_ROOT / args.vae_out
    diffusion_dir = PROJECT_ROOT / args.diffusion_out
    vae_dir.mkdir(parents=True, exist_ok=True)
    diffusion_dir.mkdir(parents=True, exist_ok=True)

    vae_checkpoint = vae_dir / "vae_last.pt"
    diffusion_checkpoint = diffusion_dir / "diffusion_last.pt"
    log = PROJECT_ROOT / "honey" / "checkpoints" / "gpu_train.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    if drive is not None:
        # Restore whatever the last session managed to save.
        for name, target in (("vae_last.pt", vae_checkpoint), ("diffusion_last.pt", diffusion_checkpoint)):
            if (drive / name).exists() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drive / name, target)
                print(f"[gpu] restored {name} from the drive")

    common = [
        "--preset", args.preset,
        "--resolution", str(args.resolution),
        "--frames", str(args.frames),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
    ]

    if not args.skip_vae:
        command = [
            sys.executable, "-m", "honey.train_vae",
            *common,
            "--steps", str(args.vae_steps),
            "--output", args.vae_out,
        ]
        if vae_checkpoint.exists():
            command += ["--resume", str(vae_checkpoint)]
        print(f"[gpu] stage 1/2: VAE, {args.vae_steps} steps")
        run_training(command, vae_checkpoint, drive, log) if drive else run_training(
            command, vae_checkpoint, vae_dir, log
        )

    if not args.skip_diffusion:
        command = [
            sys.executable, "-m", "honey.train_diffusion",
            *common,
            "--steps", str(args.diffusion_steps),
            "--vae", str(vae_checkpoint),
            "--text-lr-multiplier", "40",
            "--text-drop-rate", "0.3",
            "--output", args.diffusion_out,
        ]
        if diffusion_checkpoint.exists():
            command += ["--resume", str(diffusion_checkpoint)]
        print(f"[gpu] stage 2/2: diffusion, {args.diffusion_steps} steps")
        run_training(command, diffusion_checkpoint, drive, log) if drive else run_training(
            command, diffusion_checkpoint, diffusion_dir, log
        )

    if not args.skip_diffusion:
        sample_dir = PROJECT_ROOT / "honey" / "samples" / "gpu"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample = [
            sys.executable, "-m", "honey.sample",
            "--prompt", args.sample,
            "--preset", args.preset,
            "--vae", str(vae_checkpoint),
            "--unet", str(diffusion_checkpoint),
            "--output", str(sample_dir / "sample.mp4"),
            "--steps", "50",
            "--guidance", "3.0",
            "--frames", str(args.frames),
            "--fps", "12",
            "--scale", "2",
            "--device", args.device,
        ]
        print("[gpu] sampling a clip")
        subprocess.run(sample, cwd=str(PROJECT_ROOT), check=False)
        if drive is not None:
            mirror(sample_dir / "sample.mp4", drive / "sample.mp4")

    print("[gpu] done")


if __name__ == "__main__":
    main()
