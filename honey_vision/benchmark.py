"""Benchmark a foundation model, a fine-tune, or both.

The rules this harness enforces, because they are the ones that make a
comparison meaningful:

* **Identical prompts, seeds and settings.** The baseline and the fine-tune
  are run with the same seed list and the same generation configuration, so
  every difference is attributable to the adapter.
* **Fixed seeds.** The seed list is recorded in the report, so a run can be
  reproduced exactly.
* **Everything is saved as it happens.** Each clip and its measurements are
  written the moment they exist, so a disconnected notebook loses nothing.
* **The baseline is validated first.** Fine-tuning is only meaningful on top
  of a working baseline, so the baseline run has to produce real clips before
  anything else is attempted.

Usage:
    python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite standard
    python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite portrait
    python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite last_signal
    python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite standard \
        --adapter /path/to/adapter --compare /path/to/baseline_report.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

#: The default prompt set: the things that were hard for the from-scratch
#: model, kept so the two engines can be compared on the same ground.
STANDARD_PROMPTS: list[str] = [
    "a woman applies lipstick in a bathroom mirror, close up on her face",
    "a basketball player drives to the hoop and dunks, wide shot, handheld camera",
    "a person rides a bicycle down a city street, camera tracks alongside",
    "two people talk at a cafe table, shot over the shoulder",
    "a chef flips an omelette in a pan, close up on the hands",
    "a cat walks across a windowsill, slow gentle pan to the left",
]

#: Portrait 9:16 for vertical delivery.
PORTRAIT_PROMPTS: list[str] = [
    "a woman looks up at the rain on a window, vertical close up, soft window light",
    "a lone figure walks down a narrow stairwell, vertical framing, low angle",
    "a hand holds a small radio aerial against the sky, vertical shot, shallow depth of field",
    "a face lit by a single lamp in a dark room, vertical portrait, film grain",
    "a crowd moves through a narrow market street, vertical, camera looking up",
]

#: Cinematic prompts in the register of NeverWritten's "The Last Signal"
#: series. They are deliberately generic placeholders in that register so the
#: suite can be replaced with the series' actual shot list.
LAST_SIGNAL_PROMPTS: list[str] = [
    "a lighthouse beam sweeps through heavy fog at night, long shot, cold blue light",
    "an abandoned radio tower at dusk, slow push in, wind moving the cables",
    "a woman on a rain-soaked pier looking at the sea, medium close up, sodium street light",
    "static interference fills an old television screen in a dark room, close up",
    "a car headlights cutting through a mountain pass at night, tracking shot",
    "a hand slowly tuning a radio dial, extreme close up, shallow focus",
]

PROMPT_SUITES: dict[str, list[str]] = {
    "standard": STANDARD_PROMPTS,
    "portrait": PORTRAIT_PROMPTS,
    "last_signal": LAST_SIGNAL_PROMPTS,
}


@dataclass
class ClipResult:
    prompt: str
    seed: int
    path: str
    report_path: str
    metrics: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "seed": self.seed,
            "path": self.path,
            "report_path": self.report_path,
            "metrics": self.metrics,
            "resources": self.resources,
        }


def run_suite(
    preset: str,
    suite: str,
    output_dir: str | Path,
    seeds: list[int] | None = None,
    adapter: str | None = None,
    steps: int | None = None,
    height: int | None = None,
    width: int | None = None,
    num_frames: int | None = None,
    model_dir: str | None = None,
    device: str = "cuda",
) -> dict:
    """Generate one clip per prompt and seed, saving each one immediately."""

    from .config import get_config
    from .evaluate import score_clips
    from .pipeline import (
        build_pipeline,
        generate_with_recovery,
        load_lora_adapter,
        save_result,
    )

    if suite not in PROMPT_SUITES:
        raise KeyError(f"unknown suite {suite!r}; available: {sorted(PROMPT_SUITES)}")

    config = get_config(preset)
    if model_dir:
        config.local_dir = model_dir
    if steps is not None:
        config.num_inference_steps = steps
    if height is not None:
        config.height = height
    if width is not None:
        config.width = width
    if num_frames is not None:
        config.num_frames = num_frames

    seeds = seeds if seeds is not None else [0]
    prompts = PROMPT_SUITES[suite]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = "tuned" if adapter else "baseline"
    print(f"[honey-vision] {tag}: {len(prompts)} prompts x {len(seeds)} seeds")

    pipe = build_pipeline(config, device=device)
    if adapter:
        load_lora_adapter(pipe, adapter)

    results: list[ClipResult] = []
    clips = []

    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            started = time.perf_counter()
            frames, report = generate_with_recovery(
                pipe,
                config,
                prompt,
                build_pipe=lambda cfg: build_pipeline(cfg, device=device),
                seed=seed,
                device=device,
            )

            name = f"{tag}_{suite}_{prompt_index:02d}_seed{seed}"
            written, report_path = save_result(
                output_dir / f"{name}.mp4",
                frames,
                report,
                fps=config.fps,
            )

            result = ClipResult(
                prompt=prompt,
                seed=seed,
                path=str(written),
                report_path=str(report_path),
                resources=report.as_dict(),
            )
            results.append(result)
            clips.append(frames)

            print(
                f"[honey-vision] {name}: {report.summary()} "
                f"({time.perf_counter() - started:.1f}s wall)",
                flush=True,
            )

    # The metrics are computed once, after the clips exist.
    quality = score_clips(clips, [r.prompt for r in results], device=device)
    for result, entry in zip(results, quality["per_clip"]):
        result.metrics = entry

    report = {
        "preset": preset,
        "suite": suite,
        "tag": tag,
        "adapter": adapter or "",
        "seeds": seeds,
        "resolution": [config.width, config.height],
        "frames": config.num_frames,
        "fps": config.fps,
        "steps": config.num_inference_steps,
        "precision": getattr(config, "dtype", "auto"),
        "quality": quality,
        "clips": [result.as_dict() for result in results],
    }
    report_path = output_dir / f"{tag}_{suite}_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[honey-vision] report written to {report_path}")
    return report


def compare(baseline: dict, tuned: dict) -> dict:
    """Compare a fine-tune against a baseline run.

    Both runs must have used the same prompts and seeds; the comparison is
    paired on those, so a difference is attributable to the adapter.
    """

    baseline_index = {(c["prompt"], c["seed"]): c for c in baseline["clips"]}
    tuned_index = {(c["prompt"], c["seed"]): c for c in tuned["clips"]}
    shared = sorted(set(baseline_index) & set(tuned_index))

    if not shared:
        raise ValueError("the two runs share no prompt and seed")

    if baseline["seeds"] != tuned["seeds"]:
        print("[honey-vision] warning: the two runs used different seed lists")

    rows = []
    for key in shared:
        base = baseline_index[key]
        tune = tuned_index[key]
        rows.append(
            {
                "prompt": key[0],
                "seed": key[1],
                "clip_score": {
                    "baseline": base["metrics"].get("clip_score"),
                    "tuned": tune["metrics"].get("clip_score"),
                    "delta": (tune["metrics"].get("clip_score") or 0)
                    - (base["metrics"].get("clip_score") or 0),
                },
                "temporal_consistency": {
                    "baseline": base["metrics"].get("temporal_consistency"),
                    "tuned": tune["metrics"].get("temporal_consistency"),
                    "delta": (tune["metrics"].get("temporal_consistency") or 0)
                    - (base["metrics"].get("temporal_consistency") or 0),
                },
                "motion": {
                    "baseline": base["metrics"].get("motion"),
                    "tuned": tune["metrics"].get("motion"),
                },
                "sharpness": {
                    "baseline": base["metrics"].get("sharpness"),
                    "tuned": tune["metrics"].get("sharpness"),
                },
                "peak_vram_gb": {
                    "baseline": base["resources"].get("peak_vram_gb"),
                    "tuned": tune["resources"].get("peak_vram_gb"),
                },
            }
        )

    def mean_delta(field_name: str) -> float:
        values = [row[field_name]["delta"] for row in rows if row[field_name]["delta"] is not None]
        return sum(values) / len(values) if values else 0.0

    summary = {
        "pairs": len(rows),
        "mean_clip_score_delta": mean_delta("clip_score"),
        "mean_temporal_consistency_delta": mean_delta("temporal_consistency"),
        "baseline_retrieval": baseline["quality"]["retrieval_accuracy"],
        "tuned_retrieval": tuned["quality"]["retrieval_accuracy"],
        "baseline_clip_score": baseline["quality"]["mean_clip_score"],
        "tuned_clip_score": tuned["quality"]["mean_clip_score"],
        "rows": rows,
    }
    return summary


def validate_baseline(report: dict) -> None:
    """Refuse to continue unless the baseline run really produced clips.

    Fine-tuning on top of a broken baseline produces a broken fine-tune, and
    the failure is easy to miss because the loss still falls.
    """

    clips = report.get("clips", [])
    if not clips:
        raise RuntimeError(
            "the baseline run produced no clips; fix the baseline before fine-tuning"
        )
    missing = [clip for clip in clips if not Path(clip["path"]).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} baseline clips are missing from disk")
    empty = [clip for clip in clips if not clip.get("resources", {}).get("frames")]
    if empty:
        raise RuntimeError("the baseline run produced clips with no frames")
    print(
        f"[honey-vision] baseline validated: {len(clips)} clips, "
        f"CLIP score {report['quality']['mean_clip_score']:.4f}, "
        f"retrieval {report['quality']['retrieval_accuracy']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HONEY Vision")
    parser.add_argument("--preset", default="wan-1.3b-t2v")
    parser.add_argument("--suite", default="standard", choices=sorted(PROMPT_SUITES))
    parser.add_argument("--output", default="honey_vision/outputs/benchmark")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--compare", default=None, help="a baseline report to compare against")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    report = run_suite(
        preset=args.preset,
        suite=args.suite,
        output_dir=args.output,
        seeds=seeds,
        adapter=args.adapter,
        steps=args.steps,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        model_dir=args.model_dir,
        device=args.device,
    )

    if not args.adapter:
        validate_baseline(report)

    if args.compare:
        baseline = json.loads(Path(args.compare).read_text())
        comparison = compare(baseline, report)
        path = Path(args.output) / f"comparison_{args.suite}.json"
        path.write_text(json.dumps(comparison, indent=2))
        print(f"[honey-vision] comparison written to {path}")
        print(
            f"[honey-vision] CLIP score {comparison['baseline_clip_score']:.4f} -> "
            f"{comparison['tuned_clip_score']:.4f} "
            f"(delta {comparison['mean_clip_score_delta']:+.4f})"
        )


if __name__ == "__main__":
    main()
