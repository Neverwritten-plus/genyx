"""Measure how well a GENYX VAE reconstructs real video clips.

The decoder is the ceiling on output sharpness: if it cannot rebuild a frame
that already exists, no diffusion sample will ever look sharp. This script
encodes real clips, decodes them again and reports the reconstruction error
and how much contrast survives the round trip.

Usage:
    python3 -m genyx.evaluate_vae --checkpoint genyx/checkpoints/vae_q/vae_last.pt
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from .config import get_config
from .sample import build_vae, load_weights
from .train_vae import build_dataset
from .paths import default_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a GENYX VAE checkpoint")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--checkpoint", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    cfg = get_config(args.preset)
    device = torch.device(args.device if args.device != "auto" else cfg.train.device)

    dataset = build_dataset(cfg, args.synthetic)
    # Deterministic order: the same clips are scored every time, so numbers
    # from different checkpoints can be compared directly.
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        drop_last=True,
    )

    vae = build_vae(cfg, device).eval()
    step = load_weights(vae, args.checkpoint, device)
    print(f"[genyx] evaluating VAE checkpoint at step {step}")

    iterator = iter(loader)
    errors: list[float] = []
    original_stds: list[float] = []
    reconstructed_stds: list[float] = []

    for index in range(args.batches):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        video = batch["video"].to(device)
        with torch.no_grad():
            latent = vae.encode(video)
            reconstructed = vae.decode(latent)

        original = video.clamp(-1, 1)
        difference = (reconstructed.clamp(-1, 1) - original).abs()
        errors.append(float(difference.mean()) * 127.5)
        original_stds.append(float(original.std()) * 127.5)
        reconstructed_stds.append(float(reconstructed.clamp(-1, 1).std()) * 127.5)

    if not errors:
        print("[genyx] no batches were evaluated")
        return

    mae = sum(errors) / len(errors)
    original_std = sum(original_stds) / len(original_stds)
    reconstructed_std = sum(reconstructed_stds) / len(reconstructed_stds)
    print(f"[genyx] reconstruction MAE: {mae:.2f} (0-255 scale)")
    print(f"[genyx] contrast: {original_std:.1f} -> {reconstructed_std:.1f} "
          f"({reconstructed_std / max(original_std, 1e-6):.0%} kept)")


if __name__ == "__main__":
    main()
