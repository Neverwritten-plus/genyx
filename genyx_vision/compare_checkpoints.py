"""Compare the base model against several LoRA checkpoints, fairly.

A fine-tune is only worth keeping if it beats the model it was trained on,
and the comparison is only worth anything if both sides were produced the
same way. This script therefore holds everything fixed except the adapter:

* the same prompts, in the same order;
* the same seeds, so the noise is the same noise;
* the same steps, guidance, resolution and frame count;
* the same pipeline and the same weights, loaded once.

The output is a table with one row per checkpoint and one column per
measurement, plus a side-by-side video per prompt so the difference can be
seen and not only read.

Usage:
    python3 -m genyx_vision.compare_checkpoints \
        --base "" \
        --adapters step400=/tmp/run/honey-wan13b-lora-step00000400.safetensors \
        --adapters step800=/tmp/run/honey-wan13b-lora-step00000800.safetensors \
        --prompts "a person playing guitar by a window" \
        --seeds 0,1 \
        --output genyx_vision/reports/checkpoints
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def parse_adapters(values: list[str]) -> list[tuple[str, str]]:
    """The `--adapters name=path` arguments into pairs."""

    pairs = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"an adapter must be written name=path, got {value!r}")
        name, path = value.split("=", 1)
        pairs.append((name.strip(), path.strip()))
    return pairs


def side_by_side(clips: list[np.ndarray]) -> np.ndarray:
    """Put clips next to each other in one frame.

    The clips are resized to the smallest common height, so a checkpoint
    that produced a different resolution is still comparable.
    """

    usable = [clip for clip in clips if clip is not None and clip.shape[0] > 0]
    if not usable:
        raise ValueError("there are no clips to put side by side")
    height = min(clip.shape[1] for clip in usable)
    panels = []
    for clip in usable:
        resized = []
        for frame in clip:
            image = frame
            if image.shape[0] != height:
                scale = height / image.shape[0]
                width = max(1, int(round(image.shape[1] * scale)))
                image = np.asarray(
                    _resize_nearest(image, (height, width)), dtype=np.uint8
                )
            resized.append(image)
        panels.append(np.stack(resized))
    frames = min(panel.shape[0] for panel in panels)
    return np.concatenate([panel[:frames] for panel in panels], axis=2)


def _resize_nearest(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize an image to (height, width) without any library."""

    height, width = shape
    source_h, source_w = image.shape[:2]
    rows = (np.arange(height) * source_h // height).clip(0, source_h - 1)
    columns = (np.arange(width) * source_w // width).clip(0, source_w - 1)
    return image[rows][:, columns]


def write_video(path: str | Path, frames: np.ndarray, fps: int = 8) -> Path:
    """Write a clip to disk with the encoder the project already uses."""

    from .pipeline import write_video as _write

    return _write(path, frames, fps)


def run(
    preset: str,
    adapters: list[tuple[str, str]],
    prompts: list[str],
    seeds: list[int],
    output_dir: str | Path,
    steps: int | None = None,
    height: int | None = None,
    width: int | None = None,
    num_frames: int | None = None,
    device: str = "cuda",
    save_videos: bool = True,
) -> dict:
    """Sample every variant on every prompt and seed, then score them."""

    from .config import get_config
    from .evaluate import score_clips
    from .pipeline import build_pipeline, generate, load_lora_adapter

    config = get_config(preset)
    if steps is not None:
        config.num_inference_steps = steps
    if height is not None:
        config.height = height
    if width is not None:
        config.width = width
    if num_frames is not None:
        config.num_frames = num_frames

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The base model is sampled first, with no adapter attached. The
    # pipeline is built once and reused; only the adapter changes.
    pipe = build_pipeline(config, device=device)
    variants: list[tuple[str, object]] = [("base", None)]
    for name, path in adapters:
        if not Path(path).exists():
            raise FileNotFoundError(path)
        variants.append((name, path))

    clips: dict[str, list[np.ndarray]] = {name: [] for name, _ in variants}
    clip_prompts: list[str] = []
    resources: dict[str, list[dict]] = {name: [] for name, _ in variants}
    timings: dict[str, list[float]] = {name: [] for name, _ in variants}

    for name, path in variants:
        if path is None:
            # Remove any adapter that a previous variant attached.
            if hasattr(pipe, "unload_lora_weights"):
                try:
                    pipe.unload_lora_weights()
                except Exception:
                    pass
        else:
            load_lora_adapter(pipe, path)

        for prompt_index, prompt in enumerate(prompts):
            for seed in seeds:
                started = time.perf_counter()
                frames, report = generate(
                    pipe,
                    config,
                    prompt,
                    seed=seed,
                    device=device,
                )
                elapsed = time.perf_counter() - started
                clips[name].append(frames)
                resources[name].append(report.as_dict())
                timings[name].append(elapsed)
                if name == "base":
                    clip_prompts.append(prompt)
                print(
                    f"[genyx-vision] {name} prompt {prompt_index} seed {seed}: "
                    f"{report.summary()} ({elapsed:.1f}s)",
                    flush=True,
                )

    # Every variant saw the same prompts in the same order.
    scores: dict[str, dict] = {}
    for name, _ in variants:
        scores[name] = score_clips(clips[name], clip_prompts, device=device)

    rows = []
    for name, _ in variants:
        quality = scores[name]
        seconds = timings[name]
        rows.append(
            {
                "variant": name,
                "clips": quality["clips"],
                "clip_score": quality["mean_clip_score"],
                "temporal_consistency": quality["mean_temporal_consistency"],
                "pixel_consistency": quality["mean_pixel_consistency"],
                "motion": quality["mean_motion"],
                "sharpness": quality["mean_sharpness"],
                "retrieval_accuracy": quality["retrieval_accuracy"],
                "retrieval_chance": quality["chance_retrieval"],
                "mean_rank": quality["mean_rank"],
                "seconds_mean": float(np.mean(seconds)) if seconds else None,
                "peak_vram_gb": float(
                    np.mean([r.get("peak_vram_gb", 0.0) for r in resources[name]])
                ),
            }
        )

    baseline = rows[0]
    for row in rows:
        row["clip_score_delta"] = row["clip_score"] - baseline["clip_score"]
        row["retrieval_delta"] = row["retrieval_accuracy"] != baseline[
            "retrieval_accuracy"
        ]

    if save_videos:
        for prompt_index, prompt in enumerate(prompts):
            panels = []
            for name, _ in variants:
                index = prompt_index * len(seeds)
                panels.append(clips[name][index])
            try:
                video = side_by_side(panels)
                path = write_video(
                    output_dir / f"compare_{prompt_index:02d}.mp4", video, fps=8
                )
                print(f"[genyx-vision] side-by-side video -> {path}")
            except Exception as error:
                print(f"[genyx-vision] could not write the side-by-side video: {error}")

    report = {
        "preset": preset,
        "prompts": prompts,
        "seeds": seeds,
        "resolution": [config.width, config.height],
        "frames": config.num_frames,
        "steps": config.num_inference_steps,
        "guidance_scale": config.guidance_scale,
        "rows": rows,
        "per_clip": {
            name: scores[name]["per_clip"] for name, _ in variants
        },
    }
    path = output_dir / "comparison.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"[genyx-vision] comparison written to {path}")
    return report


def print_table(report: dict) -> None:
    """The comparison as a table, with the base model as the reference."""

    header = (
        f"{'variant':16s} {'clip':>8s} {'delta':>8s} {'temporal':>9s} "
        f"{'motion':>7s} {'sharp':>7s} {'retrieval':>12s} {'sec/clip':>9s}"
    )
    print(header)
    print("-" * len(header))
    for row in report["rows"]:
        print(
            f"{row['variant']:16s} {row['clip_score']:8.4f} "
            f"{row['clip_score_delta']:+8.4f} {row['temporal_consistency']:9.4f} "
            f"{row['motion']:7.2f} {row['sharpness']:7.2f} "
            f"{row['retrieval_accuracy']:>12s} {row['seconds_mean']:9.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare GENYX Vision checkpoints on identical prompts"
    )
    parser.add_argument("--preset", default="wan-1.3b-t2v")
    parser.add_argument(
        "--adapters",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="a LoRA checkpoint to compare; repeat for several",
    )
    parser.add_argument("--prompts", nargs="+", required=True)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--output", default="genyx_vision/reports/checkpoints")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-videos", action="store_true")
    args = parser.parse_args()

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    report = run(
        preset=args.preset,
        adapters=parse_adapters(args.adapters),
        prompts=list(args.prompts),
        seeds=seeds,
        output_dir=args.output,
        steps=args.steps,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        device=args.device,
        save_videos=not args.no_videos,
    )
    print_table(report)


if __name__ == "__main__":
    main()
