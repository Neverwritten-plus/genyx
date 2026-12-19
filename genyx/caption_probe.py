"""Measure whether a checkpoint reads its caption.

The generated-video metrics in `honey.compare_checkpoints` cannot answer
this question, and not because the model fails to answer it. CLIP cannot
identify the action in *real* UCF-101 footage at 64x64 — the frame is too
small — so a retrieval score measured on decoded 64x64 frames is at chance
whether the model followed the prompt or not. Measured this way, the
untrained network scores the same as the trained one, and the metric says
nothing about the model.

This tool asks the question in the space the model works in. The clip is
encoded into a latent, the latent is noised at a given timestep, and the
model's own loss is computed against every candidate caption. The caption
the model prefers most is the answer. Nothing is decoded to pixels, so
nothing depends on the decoder.

Because one clip and one timestep give a noisy answer, the measurement is
repeated over several timesteps and several noise seeds, and the result is
reported with a binomial test against the chance level.

Usage:
    python3 -m genyx.caption_probe \
        --unet genyx/checkpoints/diffusion_last.pt \
        --data genyx/data/extracted/UCF101_subset/val \
        --count 10 --timesteps 25,50,75,100,150 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .config import get_config
from .diffusion.schedule import GaussianDiffusion
from .evaluate import caption_retrieval, resolve_latent_stats
from .models.text_encoder import TextEncoder
from .sample import build_unet, build_vae, checkpoint_config, load_weights
from .train_utils import pick_device, seed_everything
from .paths import default_path


def binomial_p_value(hits: int, trials: int, chance: float) -> float:
    """The probability of seeing at least this many hits by chance."""

    if trials <= 0:
        return 1.0
    total = 0.0
    for k in range(hits, trials + 1):
        total += (
            math.comb(trials, k)
            * (chance**k)
            * ((1.0 - chance) ** (trials - k))
        )
    return min(1.0, total)


def probe(
    unet_path: str | None,
    vae_path: str,
    data_root: str,
    preset: str = "cpu_base",
    count: int = 10,
    timesteps: tuple[int, ...] = (25, 50, 75, 100, 150),
    seeds: tuple[int, ...] = (0, 1, 2),
    device: str = "auto",
) -> dict:
    """Ask the checkpoint which caption belongs to each clip, many times."""

    cfg = get_config(preset)
    vae_cfg = checkpoint_config(vae_path)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae
    unet_cfg = checkpoint_config(unet_path) if unet_path else None
    if unet_cfg is not None:
        cfg.unet = unet_cfg.unet
        cfg.diffusion = unet_cfg.diffusion
        cfg.data = unet_cfg.data

    device = pick_device(device if device != "auto" else cfg.train.device)
    seed_everything(0)

    vae = build_vae(cfg, device).eval()
    load_weights(vae, vae_path, device)
    unet = build_unet(cfg, device).eval()
    if unet_path is not None:
        load_weights(unet, unet_path, device)

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    from .check_checkpoint import default_dataset

    dataset = default_dataset(cfg, root=data_root)
    stats = resolve_latent_stats(device)

    hits = 0
    trials = 0
    ranks: list[float] = []
    chance = 0.0
    per_timestep: dict[str, dict] = {}

    for timestep in timesteps:
        step_hits = 0
        step_trials = 0
        step_ranks: list[float] = []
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
                latent_stats=stats,
                normalize=True,
            )
            hits += result["top1"]
            step_hits += result["top1"]
            trials += result["clips"]
            step_trials += result["clips"]
            ranks.append(result["mean_rank"])
            step_ranks.append(result["mean_rank"])
            chance = result["chance"]
        per_timestep[str(timestep)] = {
            "hits": step_hits,
            "trials": step_trials,
            "accuracy": step_hits / max(step_trials, 1),
            "mean_rank": sum(step_ranks) / max(len(step_ranks), 1),
        }

    accuracy = hits / max(trials, 1)
    return {
        "unet": unet_path,
        "data": str(data_root),
        "clips": count,
        "timesteps": list(timesteps),
        "seeds": list(seeds),
        "hits": hits,
        "trials": trials,
        "accuracy": accuracy,
        "chance": chance,
        "mean_rank": sum(ranks) / max(len(ranks), 1),
        "binomial_p": binomial_p_value(hits, trials, chance),
        "reads_the_caption": accuracy > chance,
        "by_timestep": per_timestep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure whether a checkpoint prefers the right caption"
    )
    parser.add_argument(
        "--unet",
        default=default_path("genyx/checkpoints/diffusion_last.pt"),
        help="the checkpoint to measure; 'untrained' measures a network with "
        "random weights, which is the floor the trained ones have to beat",
    )
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--data", required=True, help="the corpus to measure on")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--timesteps", default="25,50,75,100,150")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None, help="write the report as JSON")
    args = parser.parse_args()

    unet_path = args.unet
    if unet_path == "untrained":
        unet_path = None

    report = probe(
        unet_path=unet_path,
        vae_path=args.vae,
        data_root=args.data,
        preset=args.preset,
        count=args.count,
        timesteps=tuple(
            int(value) for value in args.timesteps.split(",") if value.strip()
        ),
        seeds=tuple(int(value) for value in args.seeds.split(",") if value.strip()),
        device=args.device,
    )

    print(json.dumps(report, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
