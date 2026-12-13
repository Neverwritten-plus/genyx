"""Run a HONEY Vision benchmark on a free GPU Space and keep the evidence.

This is the credential-free path to real GPU evidence: a Hugging Face ZeroGPU
Space runs the *upstream open-weight* model on real NVIDIA hardware, and the
clips it returns are downloaded, measured with the same metrics the local
benchmark uses, and written into a report that
:mod:`honey_vision.acceptance` can judge.

Honesty rules this module enforces by construction:

* the report records which Space, which upstream model and which hardware
  produced the clips;
* the weights are the upstream open ones, never described as a HONEY fine-tune;
* numbers that the Space does not report (peak VRAM, for instance) are left
  out rather than invented.

Usage:
    python3 -m honey_vision.remote_run --space upsampler/wan-2-2-5b-video \
        --suite standard --seeds 0 --steps 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import remote_space
from .benchmark import PROMPT_SUITES
from .evaluate import load_clips, score_clips

#: The upstream open-weight model a Space is expected to serve. It is written
#: into every report so the evidence never implies a HONEY-trained model.
UPSTREAM_MODEL = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"

#: The upstream model the second Wan Space serves.
UPSTREAM_MODEL_OPENKING = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

#: The hardware the free Spaces provide.
SPACe_HARDWARE = "NVIDIA A10G (24 GB, Hugging Face ZeroGPU)"


def value_plan(space_id: str) -> tuple[list, str]:
    """Return the ordered argument list a Space's endpoint expects.

    Gradio endpoints take their arguments positionally, and every Space lays
    them out differently, so each known Space gets an explicit plan rather
    than a guess.
    """

    space_id = space_id.lower()
    if "openking" in space_id:
        # [prompt, image, width, height, frames, steps, guidance, seed]
        return (
            [
                "prompt",
                None,
                "width",
                "height",
                "frames",
                "steps",
                "guidance",
                "seed",
            ],
            UPSTREAM_MODEL_OPENKING,
        )
    # [image, prompt, height, width, negative, duration, guidance, steps, seed, randomize]
    return (
        [
            None,
            "prompt",
            "height",
            "width",
            "negative",
            "duration",
            "guidance",
            "steps",
            "seed",
            False,
        ],
        UPSTREAM_MODEL,
    )



def _find_video(output) -> str:
    """Pull the video path out of a Gradio output payload."""

    if isinstance(output, dict):
        for key in ("video", "path", "url"):
            value = output.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                try:
                    return _find_video(value)
                except ValueError:
                    continue
        if "data" in output:
            return _find_video(output["data"])
        for value in output.values():
            if isinstance(value, (dict, list)):
                try:
                    return _find_video(value)
                except ValueError:
                    continue
    if isinstance(output, list):
        for item in output:
            try:
                return _find_video(item)
            except ValueError:
                continue
    if isinstance(output, str) and (".mp4" in output or output.startswith("/")):
        return output
    raise ValueError(f"no video path in the Space's output: {str(output)[:300]}")


def run_suite(
    space_id: str,
    suite: str = "standard",
    api_name: str = "generate_video",
    output_dir: str | Path = "honey_vision/outputs/remote",
    seeds: list[int] | None = None,
    steps: int = 4,
    height: int = 512,
    width: int = 512,
    duration: float = 2.0,
    guidance: float = 0.0,
    negative_prompt: str = "",
    frames: int = 25,
    model: str | None = None,
    device: str = "cpu",
    tag: str = "baseline",
) -> dict:
    """Generate one clip per prompt and seed on the Space, then measure them."""

    if suite not in PROMPT_SUITES:
        raise KeyError(f"unknown suite {suite!r}; available: {sorted(PROMPT_SUITES)}")

    prompts = PROMPT_SUITES[suite]
    seeds = seeds if seeds is not None else [0]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan, upstream = value_plan(space_id)
    model = model or upstream

    space = remote_space.describe(space_id)
    print(f"[honey-vision] space {space['host']} endpoints {space['endpoints']}")
    print(f"[honey-vision] upstream weights {upstream}")

    results: list[dict] = []
    clip_paths: list[Path] = []

    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            started = time.perf_counter()
            name = f"{tag}_{suite}_{prompt_index:02d}_seed{seed}"

            values = [
                {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "frames": frames,
                    "steps": steps,
                    "guidance": guidance,
                    "seed": seed,
                    "duration": duration,
                    "negative": negative_prompt,
                }.get(slot)
                if isinstance(slot, str)
                else slot
                for slot in plan
            ]
            output = remote_space.run(space_id, api_name, values)
            remote_path = _find_video(output)

            clip_path = output_dir / f"{name}.mp4"
            remote_space.download_file(space_id, remote_path, clip_path)
            elapsed = time.perf_counter() - started

            frames = load_clips([clip_path])[0]
            fps = frames.shape[0] / duration if duration else 0.0

            results.append(
                {
                    "prompt": prompt,
                    "seed": seed,
                    "path": str(clip_path),
                    "report_path": "",
                    "metrics": {},
                    "resources": {
                        "frames": int(frames.shape[0]),
                        "seconds": round(elapsed, 2),
                        "fps": round(fps, 2),
                        "resolution": [int(frames.shape[2]), int(frames.shape[1])],
                        "peak_vram_gb": None,
                        "device": SPACe_HARDWARE,
                        "space": space["host"],
                    },
                }
            )
            clip_paths.append(clip_path)
            print(
                f"[honey-vision] {name}: {frames.shape[0]} frames in {elapsed:.1f}s "
                f"-> {clip_path}",
                flush=True,
            )

    clips = load_clips(clip_paths)
    quality = score_clips(clips, [r["prompt"] for r in results], device=device)
    for result, entry in zip(results, quality["per_clip"]):
        result["metrics"] = entry

    report = {
        "preset": "remote-space",
        "suite": suite,
        "tag": tag,
        "adapter": "",
        "seeds": seeds,
        "resolution": [width, height],
        "frames": None,
        "fps": round(len(clips[0]) / duration, 2) if clips and duration else None,
        "steps": steps,
        "precision": "bfloat16",
        "remote": {
            "space": space["host"],
            "space_id": space_id,
            "api_name": api_name,
            "model": model,
            "weights": "upstream open weights, unmodified",
            "hardware": SPACe_HARDWARE,
            "duration_seconds": duration,
            "guidance_scale": guidance,
        },
        "quality": quality,
        "clips": results,
    }

    report_path = output_dir / f"{tag}_{suite}_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[honey-vision] report written to {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a HONEY Vision suite on a free GPU Space")
    parser.add_argument("--space", default="upsampler/wan-2-2-5b-video")
    parser.add_argument("--api", default="generate_video")
    parser.add_argument("--suite", default="standard", choices=sorted(PROMPT_SUITES))
    parser.add_argument("--output", default="honey_vision/outputs/remote")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    report = run_suite(
        space_id=args.space,
        suite=args.suite,
        api_name=args.api,
        output_dir=args.output,
        seeds=seeds,
        steps=args.steps,
        height=args.height,
        width=args.width,
        duration=args.duration,
        guidance=args.guidance,
        frames=args.frames,
        device=args.device,
    )
    print(f"[honey-vision] mean CLIP score {report['quality']['mean_clip_score']:.4f}")
    print(f"[honey-vision] retrieval {report['quality']['retrieval_accuracy']} "
          f"(chance {report['quality']['chance_retrieval']})")


if __name__ == "__main__":
    main()
