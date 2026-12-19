"""Command line entry point the Next.js API route talks to.

The web app knows nothing about where checkpoints live or how the sampler is
invoked; it calls `python -m genyx.runner` and receives either a JSON status
document or a sampled video path.

    python -m genyx.runner status
    python -m genyx.runner sample --prompt "a bouncing ball" --output out.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import gates
from .paths import PACKAGE_DIR, REPO_ROOT

PROJECT_ROOT = REPO_ROOT


def checkpoints_dir() -> Path:
    """The checkpoint directory, honouring a legacy layout.

    Checkpoints moved with the package, but a checkout that still has a
    top-level ``honey/checkpoints`` directory keeps using it so existing
    weights are found without being moved.
    """

    current = PROJECT_ROOT / "genyx" / "checkpoints"
    legacy = PROJECT_ROOT / "honey" / "checkpoints"
    if legacy.exists() and not current.exists():
        return legacy
    return current



def expected_frames(unet: Path | None, requested: int | None) -> int | None:
    """The frame count the sampler will write."""

    if requested is None:
        return None
    try:
        from .sample import checkpoint_config

        config = checkpoint_config(unet) if unet else None
    except Exception:
        config = None

    if config is None:
        return requested

    downsample = max(config.vae.temporal_downsample, 1)
    return max(requested // downsample, 1) * downsample


def expected_size(unet: Path | None, scale: int) -> tuple[int, int] | None:
    """The pixel size the sampler will write."""

    try:
        from .sample import checkpoint_config

        config = checkpoint_config(unet) if unet else None
    except Exception:
        config = None

    if config is None:
        return None

    size = int(config.data.resolution) * max(int(scale), 1)
    return size, size


def default_vae() -> Path:
    """Where the autoencoder checkpoint is expected to be.

    The path is resolved when it is asked for rather than when the module is
    imported, because the root of the repository is not known until then in
    some setups, and a path computed too early points at the wrong place.
    """

    return checkpoints_dir() / "vae_last.pt"


def unet_candidates() -> tuple[Path, ...]:
    """The places a diffusion checkpoint is looked for, newest first."""

    return (
        checkpoints_dir() / "cpu_base" / "diffusion_last.pt",
        checkpoints_dir() / "diffusion_last.pt",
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
        path = checkpoints_dir() / name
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
    """JSON-serialisable description of the local GENYX installation."""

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


def _sampler_command(
    prompt: str,
    output: Path,
    steps: int,
    guidance: float,
    seed: int,
    device: str,
    frames: int | None,
    fps: int,
    scale: int,
    vae: Path,
    unet: Path,
    start_image: Path | None = None,
    strength: float = 0.7,
) -> list[str]:
    """The command line the sampler is run with."""

    cmd = [
        sys.executable,
        "-m",
        "genyx.sample",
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

    if start_image is not None:
        cmd += [
            "--start-image",
            str(start_image),
            "--strength",
            str(strength),
        ]

    if frames is not None:
        cmd += ["--frames", str(frames)]

    return cmd


def _run_sampler(cmd: list[str], output: Path, timeout: float) -> Path:
    """Run the sampler and return the file it wrote."""

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "GENYX sampling failed:\n"
            + (result.stderr or "")[-4000:]
            + (("\nstdout:\n" + result.stdout[-2000:]) if result.stdout else "")
        )

    if not output.exists():
        candidates = sorted(output.parent.glob(f"{output.stem}*"))
        if not candidates:
            raise RuntimeError("GENYX reported success but wrote no video file.")
        output = candidates[0]

    return output


def _sample_long(
    prompt: str,
    output: Path,
    steps: int,
    guidance: float,
    seed: int,
    device: str,
    vae: Path,
    unet: Path,
    frames: int | None,
    fps: int,
    scale: int,
    segments: int,
    dialogue: str | None,
    timeout: float,
    start_image: Path | None = None,
    strength: float = 0.7,
) -> Path:
    """Build a long clip from several segments and measure the joins.

    Each segment is sampled on its own seed, the segments are dissolved
    into each other, and the frame difference across every join is
    compared with the frame difference inside the clip. The result and
    the measurement are written next to the video.
    """

    import tempfile

    from . import audio as genyx_audio
    from .longform import continuity_report, plan_segments, stitch_segments
    from .media import write_video

    segment_frames = frames or 32
    plan = plan_segments(segment_frames * segments, segment_frames)

    pieces: list = []
    with tempfile.TemporaryDirectory() as tmp:
        for index in range(plan.segment_count):
            piece_path = Path(tmp) / f"segment_{index}.mp4"
            cmd = _sampler_command(
                prompt,
                piece_path,
                steps,
                guidance,
                seed + index,
                device,
                segment_frames,
                fps,
                scale,
                vae,
                unet,
                # The start frame opens the clip; later segments continue
                # from the motion the first one established, so only the
                # first segment is anchored to the image.
                start_image=start_image if index == 0 else None,
                strength=strength,
            )
            piece = _run_sampler(cmd, piece_path, timeout)
            decoded, _ = genyx_audio.decode_video(piece)
            pieces.append(decoded)

        stitched = stitch_segments(pieces, plan.blend_frames)
        report = continuity_report(stitched, plan.seam_indices)
        write_video(output, stitched, fps=fps)

    # The stitched clip is gated like any other: it must decode, it must
    # not be blank, and it must move.
    gate_report = gates.validate_video(
        output,
        frames=None,
        fps=fps,
        size=expected_size(unet, scale),
    )
    if not gate_report.passed:
        raise RuntimeError(
            f"GENYX wrote a video that failed the quality gate: {gate_report.summary()}"
        )
    try:
        output.with_suffix(".gate.json").write_text(json.dumps(gate_report.as_dict(), indent=1))
    except OSError:
        pass

    try:
        output.with_suffix(".continuity.json").write_text(json.dumps(report, indent=1))
    except OSError:
        pass

    if dialogue and dialogue.strip():
        voice_report = genyx_audio.add_dialogue(output, dialogue, output, fps=fps)
        try:
            output.with_suffix(".voice.json").write_text(json.dumps(voice_report, indent=1))
        except OSError:
            pass

    return output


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
    dialogue: str | None = None,
    segments: int = 1,
    timeout: float = 1800.0,
    start_image: Path | None = None,
    strength: float = 0.7,
) -> Path:
    """Run a text-to-video sample and return the written video path.

    With `segments` above one, the clip is built from several independent
    segments that are dissolved into each other, and the frame
    difference across each join is measured against the frame
    difference inside the clip. The measurement is written next to the
    video; a seam that does not look like the rest of the clip is
    reported as a seam.
    """

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if vae is None:
        vae = default_vae()
    if unet is None:
        unet = resolve_unet()

    if segments > 1:
        return _sample_long(
            prompt=prompt,
            output=output,
            steps=steps,
            guidance=guidance,
            seed=seed,
            device=device,
            vae=vae,
            unet=unet,
            frames=frames,
            fps=fps,
            scale=scale,
            segments=segments,
            dialogue=dialogue,
            timeout=timeout,
            start_image=start_image,
            strength=strength,
        )

    cmd = _sampler_command(
        prompt,
        output,
        steps,
        guidance,
        seed,
        device,
        frames,
        fps,
        scale,
        vae,
        unet,
        start_image=start_image,
        strength=strength,
    )
    output = _run_sampler(cmd, output, timeout)

    # The file is checked before it is handed on. A clip that decodes into
    # the wrong number of frames, or that does not move at all, was not
    # generated, whatever the sampler said.
    report = gates.validate_video(
        output,
        frames=expected_frames(unet, frames),
        fps=fps,
        size=expected_size(unet, scale),
    )
    if not report.passed:
        raise RuntimeError(f"GENYX wrote a video that failed the quality gate: {report.summary()}")

    # The report is written next to the video so that the caller can say
    # what was checked, rather than only whether it passed.
    try:
        report_path = output.with_suffix(".gate.json")
        report_path.write_text(json.dumps(report.as_dict(), indent=1))
    except OSError:
        pass

    # Dialogue is added after the gate, because the gate describes the
    # video the sampler produced. The mouth is driven by the loudness of
    # the speech, so the motion is aligned with the audio but is not
    # phoneme-accurate; the report says as much.
    if dialogue and dialogue.strip():
        from . import audio as genyx_audio

        voice_report = genyx_audio.add_dialogue(output, dialogue, output, fps=fps)
        try:
            report_path = output.with_suffix(".voice.json")
            report_path.write_text(json.dumps(voice_report, indent=1))
        except OSError:
            pass

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="GENYX runtime helper")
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
    sample_parser.add_argument(
        "--start-image",
        default=None,
        help="a still frame the clip starts from (image-to-video)",
    )
    sample_parser.add_argument(
        "--strength",
        type=float,
        default=0.7,
        help="with --start-image, how much of the frame may change (0..1)",
    )
    sample_parser.add_argument(
        "--dialogue",
        default=None,
        help="a line of dialogue to speak over the clip",
    )
    sample_parser.add_argument(
        "--segments",
        type=int,
        default=1,
        help="build the clip from this many segments, dissolved together",
    )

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
        dialogue=args.dialogue,
        segments=args.segments,
        start_image=Path(args.start_image) if args.start_image else None,
        strength=args.strength,
    )
    print(path)


if __name__ == "__main__":
    main()
