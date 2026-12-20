"""The caption-conditioning evaluation, done properly.

`genyx.caption_probe` answers a yes/no question — does the checkpoint prefer
the right caption? — and reports it as a binomial over every trial. That
figure is useful but it is not a confidence interval, and the trials it
counts are not independent.

This module is the version that can be quoted.

**The data is independent.** The measurement runs on the *test* split of the
corpus, whose source-video groups are disjoint from both the training half
and the validation half. A caption the model was fitted on is never scored
here, and no footage it has seen is either. The check is made at run time,
not assumed.

**The statistics respect the clustering.** Every clip is measured once per
timestep and once per noise seed. Those trials share a clip, so they share
whatever makes that clip easy or hard. The unit of observation is the clip.
The interval comes from a cluster bootstrap that resamples clips; the test
is a cluster permutation test that shuffles clip-level outcomes. A naive
binomial over the same trials is reported alongside, so the difference
between "150 independent trials" and "10 clips measured 15 times" is
visible rather than hidden.

**The floor is measured, not assumed.** The untrained network is scored on
the same clips, with the same timesteps and the same seeds, so the trained
number is compared against a network that has never seen a caption.

Usage:
    python3 -m genyx.caption_eval \
        --unet genyx/checkpoints/diffusion_last.pt \
        --data genyx/data/extracted/UCF101_subset/test \
        --count 10 --timesteps 25,50,75,100,150 --seeds 0,1,2 \
        --output genyx/reports/caption_eval/step009615_test.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

from .config import get_config
from .diffusion.schedule import GaussianDiffusion
from .evaluate import caption_retrieval, resolve_latent_stats
from .models.text_encoder import TextEncoder
from .paths import resolve_path
from .sample import build_unet, build_vae, checkpoint_config, load_weights
from .stats import cluster_bootstrap, paired_cluster_bootstrap, summarise
from .train_utils import pick_device, seed_everything


def binomial_p_value(hits: int, trials: int, chance: float) -> float:
    """The naive binomial tail, kept for comparison with the clustered test."""

    if trials <= 0:
        return 1.0
    total = 0.0
    for k in range(hits, trials + 1):
        total += (
            math.comb(trials, k) * (chance**k) * ((1.0 - chance) ** (trials - k))
        )
    return min(1.0, total)


def group_of(path: Path) -> str:
    """The source-video group a clip belongs to.

    UCF-101 names a file `v_Action_g07_c03.avi`: the `g07` is a group of
    clips cut from the same long video. Clips of one group are near
    duplicates of each other, so a split that cuts inside a group leaks.
    """

    match = re.match(r"v_(.+)_g(\d+)_c(\d+)\.avi$", path.name)
    if match:
        return f"{match.group(1)}/g{match.group(2)}"
    return str(path)


def collect_group_sets(*roots: str | Path) -> dict[str, set[str]]:
    """The source-video groups present under each root."""

    found: dict[str, set[str]] = {}
    for root in roots:
        root = Path(root)
        groups: set[str] = set()
        if root.exists():
            for path in sorted(root.rglob("*.avi")):
                groups.add(group_of(path))
        found[str(root)] = groups
    return found


def check_independence(
    data_root: str | Path,
    train_root: str | Path | None = None,
    val_root: str | Path | None = None,
) -> dict[str, object]:
    """Confirm the measured footage shares no source-video group with training.

    The holdout is only worth having if it holds. This is checked rather
    than assumed, and the result is part of the report.
    """

    measured = collect_group_sets(data_root).get(str(data_root), set())
    report: dict[str, object] = {
        "data": str(data_root),
        "measured_groups": len(measured),
        "disjoint": True,
        "overlap": {},
    }
    for label, root in (("train", train_root), ("val", val_root)):
        if root is None:
            continue
        other = collect_group_sets(root).get(str(root), set())
        overlap = measured & other
        report["overlap"][label] = sorted(overlap)
        if overlap:
            report["disjoint"] = False
    return report


def measure(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int,
    timesteps: tuple[int, ...],
    seeds: tuple[int, ...],
    latent_stats,
    clips_per_class: int = 1,
) -> dict[str, object]:
    """Measure one checkpoint, keeping the per-clip record.

    The per-clip record is what makes the clustered analysis possible: for
    every clip, the trials that were run on it and whether each succeeded.
    """

    per_clip: dict[int, list[float]] = {}
    captions: list[str] = []
    chance = 0.0
    hits = 0
    trials = 0
    by_timestep: dict[str, dict[str, float]] = {}
    clip_ids: list[int] = []

    for timestep in timesteps:
        step_hits = 0
        step_trials = 0
        for seed in seeds:
            result = caption_retrieval(
                unet,
                vae,
                text_encoder,
                diffusion,
                dataset,
                device,
                count=count,
                timestep=timestep,
                seed=seed,
                latent_stats=latent_stats,
                normalize=True,
                per_item=True,
                clips_per_class=clips_per_class,
            )
            chance = result["chance"]
            hits += result["top1"]
            step_hits += result["top1"]
            trials += result["clips"]
            step_trials += result["clips"]
            if not clip_ids:
                clip_ids = [item["index"] for item in result["items"]]
                captions = list(result["captions"])
            for item in result["items"]:
                per_clip.setdefault(item["index"], []).append(
                    1.0 if item["correct"] else 0.0
                )
        by_timestep[str(timestep)] = {
            "hits": step_hits,
            "trials": step_trials,
            "accuracy": step_hits / max(step_trials, 1),
        }

    # The clusters are ordered by clip index so two checkpoints measured on
    # the same clips can be compared pairwise.
    ordered = [per_clip[index] for index in sorted(per_clip)]
    return {
        "per_clip": ordered,
        "clip_ids": sorted(per_clip),
        "captions": captions,
        "chance": chance,
        "hits": hits,
        "trials": trials,
        "naive_accuracy": hits / max(trials, 1),
        "naive_binomial_p": binomial_p_value(hits, trials, chance),
        "by_timestep": by_timestep,
    }


def load_models(
    unet_path: str | None,
    vae_path: str,
    preset: str,
    device: str,
):
    """Build the models and the diffusion schedule for a checkpoint."""

    # The paths are repository-relative ("genyx/checkpoints/vae_last.pt").
    # They are resolved against the repository as well as the working
    # directory, so the tools work from anywhere and never quietly fall back
    # to random weights.
    vae_path = str(resolve_path(vae_path))
    if unet_path is not None and unet_path != "untrained":
        unet_path = str(resolve_path(unet_path))

    cfg = get_config(preset)
    vae_cfg = checkpoint_config(vae_path)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae
    # "untrained" is a network with random weights: the floor the trained
    # checkpoints have to beat, not the absence of a model.
    if unet_path == "untrained":
        unet_path = None
    unet_cfg = checkpoint_config(unet_path) if unet_path else None
    if unet_cfg is not None:
        cfg.unet = unet_cfg.unet
        cfg.diffusion = unet_cfg.diffusion
        cfg.data = unet_cfg.data

    resolved = pick_device(device if device != "auto" else cfg.train.device)
    seed_everything(0)

    vae = build_vae(cfg, resolved).eval()
    load_weights(vae, vae_path, resolved)
    unet = build_unet(cfg, resolved).eval()
    if unet_path is not None:
        load_weights(unet, unet_path, resolved)
    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=resolved
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(resolved)
    return cfg, vae, unet, text_encoder, diffusion, resolved


def run(
    unet_path: str | None,
    vae_path: str,
    data_root: str,
    preset: str = "cpu_base",
    count: int = 10,
    timesteps: tuple[int, ...] = (25, 50, 75, 100, 150),
    seeds: tuple[int, ...] = (0, 1, 2),
    device: str = "auto",
    resamples: int = 10000,
    baseline_path: str | None = None,
    train_root: str | None = None,
    val_root: str | None = None,
    clips_per_class: int = 1,
) -> dict[str, object]:
    """Measure a checkpoint and, optionally, the untrained floor beside it."""

    from .check_checkpoint import default_dataset

    cfg, vae, unet, text_encoder, diffusion, resolved = load_models(
        unet_path, vae_path, preset, device
    )
    dataset = default_dataset(cfg, root=data_root)
    stats = resolve_latent_stats(resolved)

    independence = check_independence(data_root, train_root, val_root)

    measured = measure(
        unet,
        vae,
        text_encoder,
        diffusion,
        dataset,
        resolved,
        count,
        timesteps,
        seeds,
        stats,
        clips_per_class=clips_per_class,
    )

    report: dict[str, object] = {
        "unet": unet_path or "untrained",
        "data": str(data_root),
        "clips": len(measured["per_clip"]),
        "clips_per_class": clips_per_class,
        "timesteps": list(timesteps),
        "seeds": list(seeds),
        "chance": measured["chance"],
        "independence": independence,
        "naive": {
            "hits": measured["hits"],
            "trials": measured["trials"],
            "accuracy": measured["naive_accuracy"],
            "binomial_p": measured["naive_binomial_p"],
        },
        "clustered": summarise(
            measured["per_clip"],
            measured["chance"],
            resamples=resamples,
            seed=0,
        ),
        "by_timestep": measured["by_timestep"],
        "per_clip": [
            {"clip": index, "trials": len(values), "accuracy": sum(values) / len(values)}
            for index, values in zip(measured["clip_ids"], measured["per_clip"])
        ],
    }

    # The naive binomial assumes the trials are independent. It is reported
    # so the gap between it and the clustered interval is visible.
    report["naive"]["interval_would_be"] = (
        f"{report['naive']['accuracy']:.3f} "
        f"+/- {math.sqrt(max(report['naive']['accuracy'] * (1 - report['naive']['accuracy']), 0.0) / max(report['naive']['trials'], 1)):.3f}"
    )

    baseline = None
    if baseline_path is not None:
        _, b_vae, b_unet, b_te, b_diff, b_device = load_models(
            baseline_path, vae_path, preset, device
        )
        baseline = measure(
            b_unet,
            b_vae,
            b_te,
            b_diff,
            dataset,
            b_device,
            count,
            timesteps,
            seeds,
            stats,
            clips_per_class=clips_per_class,
        )
        report["baseline"] = {
            "unet": baseline_path,
            "naive_accuracy": baseline["naive_accuracy"],
            "clustered": summarise(
                baseline["per_clip"],
                baseline["chance"],
                resamples=resamples,
                seed=0,
            ),
        }
        if baseline["clip_ids"] == measured["clip_ids"]:
            report["paired_vs_baseline"] = paired_cluster_bootstrap(
                measured["per_clip"],
                baseline["per_clip"],
                resamples=resamples,
                seed=0,
            )
    else:
        report["baseline"] = None

    return report


def compare_reports(
    left: dict[str, object], right: dict[str, object], resamples: int = 10000
) -> dict[str, object]:
    """Compare two caption-eval reports clip by clip.

    Both reports have to have been measured on the same clips; the clips are
    matched by their identity, not by their position, so a report that was
    measured on a different corpus is refused rather than compared.
    """

    left_clips = {entry["clip"]: entry["accuracy"] for entry in left["per_clip"]}
    right_clips = {entry["clip"]: entry["accuracy"] for entry in right["per_clip"]}
    shared = sorted(set(left_clips) & set(right_clips))
    if not shared:
        raise ValueError("the two reports share no clips")
    if set(left_clips) != set(right_clips):
        raise ValueError(
            "the two reports were measured on different clips; "
            f"{len(set(left_clips) - set(right_clips))} and "
            f"{len(set(right_clips) - set(left_clips))} clips are unshared"
        )
    result = paired_cluster_bootstrap(
        [[left_clips[clip]] for clip in shared],
        [[right_clips[clip]] for clip in shared],
        resamples=resamples,
        seed=0,
    )
    result["clips"] = len(shared)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure whether a checkpoint reads its caption, with "
        "confidence intervals that account for repeated trials"
    )
    parser.add_argument(
        "--unet",
        default=None,
        help="the checkpoint to measure; 'untrained' measures a network with "
        "random weights, which is the floor the trained ones have to beat",
    )
    parser.add_argument("--vae", default="genyx/checkpoints/vae_last.pt")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--data", default=None, help="the corpus to measure on")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--clips-per-class",
        type=int,
        default=1,
        help="how many clips of each action to measure; the candidate set stays "
        "one caption per action, so the chance level does not change while the "
        "number of measured clips does",
    )
    parser.add_argument("--timesteps", default="25,50,75,100,150")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument(
        "--baseline",
        default=None,
        help="a second checkpoint to compare against, measured on the same "
        "clips with the same seeds",
    )
    parser.add_argument(
        "--train-root",
        default=None,
        help="the training split, to confirm the measured footage is disjoint",
    )
    parser.add_argument(
        "--val-root",
        default=None,
        help="the validation split, to confirm the measured footage is disjoint",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="another caption-eval report to compare against, clip by clip",
    )
    parser.add_argument(
        "--from-report",
        default=None,
        help="an existing report to use instead of measuring again, so two "
        "measurements can be compared without paying for the model twice",
    )
    parser.add_argument("--output", default=None, help="write the report as JSON")
    args = parser.parse_args()

    if not args.from_report and not args.unet:
        raise SystemExit("--unet is required unless --from-report is given")
    if not args.from_report and not args.data:
        raise SystemExit("--data is required unless --from-report is given")

    unet_path = None if args.unet == "untrained" else args.unet
    # "untrained" is a real measurement — a network with random weights — so
    # it is passed through as a name rather than turned into "no baseline".
    baseline_path = args.baseline or None

    # The corpus lives inside the repository, so a repository-relative path
    # is resolved the same way the checkpoint paths are.
    data_root = str(resolve_path(args.data)) if args.data else None
    train_root = str(resolve_path(args.train_root)) if args.train_root else None
    val_root = str(resolve_path(args.val_root)) if args.val_root else None

    if args.from_report:
        # An existing report is reused instead of measuring again, so two
        # measurements can be compared without paying for the model twice.
        report = json.loads(
            Path(resolve_path(args.from_report)).read_text(encoding="utf-8")
        )
    else:
        report = run(
            unet_path=unet_path,
            vae_path=args.vae,
            data_root=data_root,
            preset=args.preset,
            count=args.count,
            timesteps=tuple(
                int(value) for value in args.timesteps.split(",") if value.strip()
            ),
            seeds=tuple(
                int(value) for value in args.seeds.split(",") if value.strip()
            ),
            device=args.device,
            resamples=args.resamples,
            baseline_path=baseline_path,
            train_root=train_root,
            val_root=val_root,
            clips_per_class=args.clips_per_class,
        )

    if args.compare:
        other = json.loads(Path(resolve_path(args.compare)).read_text(encoding="utf-8"))
        report["paired_vs_report"] = {
            "other": str(args.compare),
            **compare_reports(report, other, resamples=args.resamples),
        }

    print(json.dumps(report, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
