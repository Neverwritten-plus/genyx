"""Turn a GPU run's artefacts into an objective acceptance verdict.

The acceptance test for HONEY Vision is: *does the engine produce a real,
recognisable video on a free GPU, and is the claim backed by evidence?* That
question is answered by looking at what a run actually wrote, not by how it
felt at the time.

This module takes the artefacts a notebook run leaves behind — the benchmark
report, the clips, the per-clip measurements and the resource numbers — and
checks them against explicit criteria. It is deliberately runnable on a plain
CPU, because the evidence has to be checkable by someone who was not in the
GPU session.

What it refuses to do:
* accept a report whose clips are missing from disk;
* accept a "successful" run whose metrics are all zeros (a silent failure);
* accept a still image dressed up as a video;
* accept a retrieval score at or below chance as evidence of prompt
  following.

Usage:
    python3 -m honey_vision.acceptance --report outputs/benchmark/baseline_standard_report.json
    python3 -m honey_vision.acceptance --report ... --tuned outputs/.../tuned_standard_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Criterion:
    """One acceptance criterion and the outcome of checking it."""

    name: str
    passed: bool
    detail: str
    value: object = None
    required: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Acceptance:
    criteria: list[Criterion] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.criteria if c.required)

    @property
    def failures(self) -> list[Criterion]:
        return [c for c in self.criteria if not c.passed]

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "criteria": [c.as_dict() for c in self.criteria],
            "metrics": self.metrics,
            "failures": [c.name for c in self.failures],
        }

    def render(self) -> str:
        lines = []
        for criterion in self.criteria:
            mark = "PASS" if criterion.passed else ("FAIL" if criterion.required else "WARN")
            lines.append(f"[{mark}] {criterion.name}: {criterion.detail}")
        lines.append("")
        lines.append("acceptance: PASSED" if self.passed else "acceptance: FAILED")
        return "\n".join(lines)


#: Minimum mean CLIP score for a clip to be considered prompt-aligned.
MIN_CLIP_SCORE = 0.20

#: Minimum motion (mean frame-to-frame pixel change, 0-255 scale).
MIN_MOTION = 0.5

#: Minimum temporal consistency between consecutive frames.
MIN_TEMPORAL_CONSISTENCY = 0.70

#: Minimum sharpness (mean gradient magnitude, 0-255 scale).
MIN_SHARPNESS = 0.5


def _get(report: dict, *path, default=None):
    node: object = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def check_report(report: dict, report_path: str | Path | None = None) -> Acceptance:
    """Check one benchmark report against the acceptance criteria."""

    acceptance = Acceptance()

    clips = report.get("clips") or []
    acceptance.metrics = {
        "suite": report.get("suite"),
        "tag": report.get("tag"),
        "preset": report.get("preset"),
        "clips": len(clips),
        "resolution": report.get("resolution"),
        "frames": report.get("frames"),
        "seeds": report.get("seeds"),
    }

    # 1. the run produced clips at all
    acceptance.criteria.append(
        Criterion(
            name="clips_produced",
            passed=len(clips) > 0,
            detail=f"{len(clips)} clips in the report",
            value=len(clips),
        )
    )

    # 2. the clips are on disk, with frames in them
    missing: list[str] = []
    empty: list[str] = []
    if report_path is not None:
        base = Path(report_path).parent
        for clip in clips:
            path = Path(clip.get("path", ""))
            if not path.is_absolute():
                path = base / path
            if not path.exists():
                missing.append(str(path))
                continue
            if path.stat().st_size == 0:
                empty.append(str(path))
    acceptance.criteria.append(
        Criterion(
            name="clips_on_disk",
            passed=not missing and not empty,
            detail=(
                "every clip is present with a non-zero size"
                if not missing and not empty
                else f"{len(missing)} missing, {len(empty)} empty"
            ),
            value={"missing": len(missing), "empty": len(empty)},
        )
    )

    # 3. the clips actually contain frames
    frame_counts = [int(clip.get("resources", {}).get("frames") or 0) for clip in clips]
    total_frames = sum(frame_counts)
    acceptance.criteria.append(
        Criterion(
            name="frames_present",
            passed=total_frames > 0,
            detail=f"{total_frames} frames across {len(clips)} clips",
            value=total_frames,
        )
    )

    # 4. the frames are not a still image
    motion = _get(report, "quality", "mean_motion", default=0.0) or 0.0
    acceptance.criteria.append(
        Criterion(
            name="moves",
            passed=motion > MIN_MOTION,
            detail=f"mean motion {motion:.3f} (needs > {MIN_MOTION})",
            value=motion,
        )
    )

    # 5. the frames are not noise, and not a blur
    sharpness = _get(report, "quality", "mean_sharpness", default=0.0) or 0.0
    acceptance.criteria.append(
        Criterion(
            name="sharp",
            passed=sharpness > MIN_SHARPNESS,
            detail=f"mean sharpness {sharpness:.3f} (needs > {MIN_SHARPNESS})",
            value=sharpness,
        )
    )

    # 6. consecutive frames agree: no flicker, no drift
    consistency = _get(report, "quality", "mean_temporal_consistency", default=0.0) or 0.0
    acceptance.criteria.append(
        Criterion(
            name="temporally_consistent",
            passed=consistency >= MIN_TEMPORAL_CONSISTENCY,
            detail=(
                f"temporal consistency {consistency:.3f} "
                f"(needs >= {MIN_TEMPORAL_CONSISTENCY})"
            ),
            value=consistency,
        )
    )

    # 7. the clips match their prompts
    clip_score = _get(report, "quality", "mean_clip_score", default=0.0) or 0.0
    acceptance.criteria.append(
        Criterion(
            name="prompt_aligned",
            passed=clip_score >= MIN_CLIP_SCORE,
            detail=f"mean CLIP score {clip_score:.4f} (needs >= {MIN_CLIP_SCORE})",
            value=clip_score,
        )
    )

    # 8. the prompt is what identifies the clip, not the clip set
    correct = _get(report, "quality", "retrieval_correct")
    total = len(clips) or 1
    distinct = _get(report, "quality", "distinct_prompts") or total
    chance = 1 / distinct if distinct else 1.0
    accuracy = (correct / total) if correct is not None else 0.0
    acceptance.criteria.append(
        Criterion(
            name="above_chance_retrieval",
            passed=bool(correct is not None and accuracy > chance),
            detail=(
                f"retrieval {correct}/{total} = {accuracy:.3f} "
                f"(chance {chance:.3f} over {distinct} prompts)"
            ),
            value=accuracy,
        )
    )

    # 9. it ran on a GPU, and the numbers are recorded
    precision = report.get("precision", "")
    peak_vram = None
    for clip in clips:
        peak = clip.get("resources", {}).get("peak_vram_gb")
        if peak:
            peak_vram = peak if peak_vram is None else max(peak_vram, peak)

    # A remote run on a free Space reports its hardware but cannot report the
    # peak VRAM of a local process. The criterion accepts either record, and
    # says which one it found, rather than inventing a number.
    hardware = _get(report, "remote", "hardware", default="") or ""
    recorded = []
    if peak_vram is not None:
        recorded.append(f"peak VRAM {peak_vram}")
    if hardware:
        recorded.append(f"hardware {hardware}")
    passed = precision not in ("", "float32") and bool(recorded)
    acceptance.criteria.append(
        Criterion(
            name="gpu_run",
            passed=passed,
            detail=(
                f"precision {precision}, "
                + (", ".join(recorded) if recorded else "no GPU record")
            ),
            value={"precision": precision, "peak_vram_gb": peak_vram, "hardware": hardware},
        )
    )

    return acceptance


def check_tuning(baseline: dict, tuned: dict) -> Acceptance:
    """Check that a fine-tune is a real improvement over its baseline."""

    from .benchmark import compare

    acceptance = Acceptance()
    try:
        comparison = compare(baseline, tuned)
    except ValueError as error:
        acceptance.criteria.append(
            Criterion(name="paired_comparison", passed=False, detail=str(error))
        )
        return acceptance

    acceptance.metrics = {
        "pairs": comparison["pairs"],
        "mean_clip_score_delta": comparison["mean_clip_score_delta"],
        "baseline_clip_score": comparison["baseline_clip_score"],
        "tuned_clip_score": comparison["tuned_clip_score"],
        "baseline_retrieval": comparison["baseline_retrieval"],
        "tuned_retrieval": comparison["tuned_retrieval"],
    }

    acceptance.criteria.append(
        Criterion(
            name="paired",
            passed=comparison["pairs"] > 0,
            detail=f"{comparison['pairs']} prompt and seed pairs",
            value=comparison["pairs"],
        )
    )

    delta = comparison["mean_clip_score_delta"]
    acceptance.criteria.append(
        Criterion(
            name="clip_score_improved",
            passed=delta > 0,
            detail=(
                f"mean CLIP score {comparison['baseline_clip_score']:.4f} -> "
                f"{comparison['tuned_clip_score']:.4f} ({delta:+.4f})"
            ),
            value=delta,
        )
    )

    return acceptance


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate HONEY Vision GPU evidence")
    parser.add_argument("--report", required=True, help="the baseline benchmark report")
    parser.add_argument("--tuned", default=None, help="an optional fine-tune report to compare")
    parser.add_argument("--output", default=None, help="where to write acceptance.json")
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.loads(report_path.read_text())

    acceptance = check_report(report, report_path)
    print(acceptance.render())

    result = {"baseline": acceptance.as_dict()}

    if args.tuned:
        tuned_path = Path(args.tuned)
        tuned = json.loads(tuned_path.read_text())
        tuning = check_tuning(report, tuned)
        print()
        print(tuning.render())
        result["tuning"] = tuning.as_dict()

    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(f"\nwritten to {args.output}")

    ok = acceptance.passed and (not args.tuned or result["tuning"]["passed"])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
