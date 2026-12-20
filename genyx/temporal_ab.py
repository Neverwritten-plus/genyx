"""Analyse the temporal-term A/B from the training logs.

The arms were resumed from the same step-60000 checkpoint, with the same
seed, the same data order and the same learning rate; only the temporal term
differs:

* ``plain``       -- no temporal term;
* ``structure``   -- the temporal term in ``structure`` mode;
* ``smooth``      -- the temporal term in ``smooth`` mode;
* ``excess``      -- the temporal term in ``excess`` mode.

The trainer's own evaluation is deterministic (the same prompts, the same
seeds, ``seed=1000 + index``), so the numbers at a given step are paired
across arms and the difference at a step is the difference the term made.

Usage::

    python3 -m genyx.temporal_ab --plain genyx/reports/temporal_ab/train_plain.log \\
        --arm structure=genyx/reports/temporal_ab/train_structure.log \\
        --arm smooth=genyx/reports/temporal_ab/train_smooth.log \\
        --arm excess=genyx/reports/temporal_ab/train_excess.log \\
        --output genyx/reports/temporal_ab/report.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .stats import one_sample_sign_flip_test, paired_cluster_bootstrap

EVAL_LINE = re.compile(
    r"\[genyx\] eval at step (\d+): (.*)"
)

METRICS = (
    "clip_alignment",
    "consistency",
    "motion",
    "flicker",
    "sharpness",
    "contrast",
    "retrieval_top1",
)


def parse_log(path: str | Path) -> dict[int, dict[str, float]]:
    """The evaluation numbers of one training run, keyed by step."""

    evaluations: dict[int, dict[str, float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = EVAL_LINE.search(line)
        if not match:
            continue
        step = int(match.group(1))
        values: dict[str, float] = {}
        for token in match.group(2).split():
            if "=" not in token:
                continue
            key, _, raw = token.partition("=")
            try:
                values[key] = float(raw)
            except ValueError:
                continue
        evaluations[step] = values
    return evaluations


def split_runs(path: str | Path) -> list[dict[int, dict[str, float]]]:
    """The evaluations of each run in a log that holds several runs.

    The arms are launched from one script, so they share a log file. Each
    run announces itself with "resumed from step", which is where one run
    ends and the next begins.
    """

    runs: list[dict[int, dict[str, float]]] = []
    current: dict[int, dict[str, float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "resumed from step" in line:
            if current:
                runs.append(current)
                current = {}
            continue
        match = EVAL_LINE.search(line)
        if not match:
            continue
        step = int(match.group(1))
        values: dict[str, float] = {}
        for token in match.group(2).split():
            if "=" not in token:
                continue
            key, _, raw = token.partition("=")
            try:
                values[key] = float(raw)
            except ValueError:
                continue
        current[step] = values
    if current:
        runs.append(current)
    return runs


def paired(
    left: dict[int, dict[str, float]],
    right: dict[int, dict[str, float]],
    metric: str,
) -> dict[str, object]:
    """The paired difference ``left - right`` over the steps both arms share."""

    steps = sorted(
        s for s in set(left) & set(right) if metric in left[s] and metric in right[s]
    )
    differences = [left[s][metric] - right[s][metric] for s in steps]
    if not differences:
        return {"steps": [], "pairs": 0}
    # Each step is one cluster (one evaluation of one model), and the same
    # step is the same evaluation in both arms, so the comparison is paired.
    interval = paired_cluster_bootstrap(
        [[value] for value in differences], [[0.0] for _ in differences]
    )
    test = one_sample_sign_flip_test(differences, 0.0)
    return {
        "metric": metric,
        "steps": steps,
        "pairs": len(differences),
        "left_mean": sum(left[s][metric] for s in steps) / len(steps),
        "right_mean": sum(right[s][metric] for s in steps) / len(steps),
        "differences": differences,
        "mean_difference": interval["estimate"],
        "ci_low": interval["low"],
        "ci_high": interval["high"],
        "p_value": test["p_value"],
        "significant": bool(interval["low"] > 0.0 or interval["high"] < 0.0),
        "test": "paired cluster bootstrap over the shared steps, sign-flip p",
    }


def load_arm(path: str | Path) -> dict[int, dict[str, float]]:
    """The evaluations of one arm.

    A log that holds more than one run is ambiguous for a single arm, so it
    is refused rather than guessed at: the arms were launched one after
    another into one log only once, and that log has since been split.
    """

    runs = split_runs(path)
    if not runs:
        return {}
    if len(runs) > 1:
        raise ValueError(
            f"{path} holds {len(runs)} runs; split it into one file per arm first"
        )
    return runs[0]


def run(
    plain_path: str | Path,
    arms: dict[str, str | Path],
) -> dict[str, object]:
    """Compare every arm with the plain arm, step by step."""

    plain = load_arm(plain_path)
    evaluations: dict[str, dict[str, dict[str, float]]] = {"plain": plain}
    for name, path in arms.items():
        evaluations[name] = load_arm(path)

    report: dict[str, object] = {
        "design": {
            "resume": "genyx/checkpoints/diffusion_last.pt (step 60000)",
            "identical": [
                "seed",
                "data order",
                "learning rate",
                "batch size",
                "evaluation prompts and seeds",
            ],
            "different": "the temporal-consistency term",
            "arms": {
                "plain": str(plain_path),
                **{name: str(path) for name, path in arms.items()},
            },
        },
        "evaluations": {
            name: {str(k): v for k, v in sorted(evals.items())}
            for name, evals in evaluations.items()
        },
        "paired": {},
    }

    pairs = {
        f"{name}_vs_plain": (evaluations[name], plain)
        for name in arms
    }
    for name, (left, right) in pairs.items():
        block = {}
        for metric in METRICS:
            result = paired(left, right, metric)
            if result.get("pairs"):
                block[metric] = result
        report["paired"][name] = block

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse the temporal-term A/B from the training logs"
    )
    parser.add_argument("--plain", required=True)
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="an arm and the log it was trained in; repeatable",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="where to write the JSON report; the report is printed either way",
    )
    args = parser.parse_args()

    arms: dict[str, str] = {}
    for item in args.arm:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--arm needs NAME=PATH, got {item!r}")
        arms[name] = path

    report = run(args.plain, arms)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
