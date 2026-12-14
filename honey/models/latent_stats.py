"""Normalise the autoencoder's latent space before diffusion sees it.

The diffusion process starts from a standard normal and its noise schedule
assumes the data it is denoising also has unit scale and zero mean. The
autoencoder's latents do not: measured on this corpus they have per-channel
means between -0.71 and +0.40 and a standard deviation of 0.73. A small
U-Net trained directly on them has to spend capacity re-learning that offset
and scale, and what it cannot learn shows up as a sampled latent in the wrong
region of latent space — which the decoder then renders as a washed-out,
blurry frame.

The fix is the one the latent-diffusion literature uses: measure the latent
statistics on the training set, subtract the mean and divide by the standard
deviation before the diffusion model, and invert it before the decoder. The
model then denoises a distribution that matches the schedule it was written
for, which is cheaper to learn and samples in the right place.

The statistics are per-channel and stored next to the VAE checkpoint, so a
sampler and a trainer that load the same file agree on the transform.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


DEFAULT_STATS_PATH = Path(__file__).with_name("latent_stats.npz")


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.float32))


def fit_latent_stats(
    vae,
    dataset,
    device: torch.device | str = "cpu",
    count: int = 32,
    path: str | Path = DEFAULT_STATS_PATH,
) -> Path:
    """Measure per-channel latent mean and std over a sample of the corpus.

    Only a sample is needed: the statistics are a property of the encoder,
    not of any one clip, and a few dozen clips pin them down to the precision
    that matters. Each clip contributes its own mean and variance, weighted by
    how many values it has, so a short clip does not dominate.
    """

    path = Path(path)
    total = 0
    mean_sum = None
    sq_sum = None

    with torch.no_grad():
        for index in range(min(count, len(dataset))):
            clip = dataset[index]["video"].unsqueeze(0).to(device)
            latents = vae.encode(clip).float()
            # Reduce over batch, time and space; keep the channel axis.
            flat = latents.permute(1, 0, 2, 3, 4).reshape(latents.shape[1], -1)
            if mean_sum is None:
                mean_sum = flat.sum(dim=1)
                sq_sum = (flat**2).sum(dim=1)
            else:
                mean_sum += flat.sum(dim=1)
                sq_sum += (flat**2).sum(dim=1)
            total += flat.shape[1]

    if total == 0:
        raise ValueError("no clips were available to measure latent statistics")

    mean = mean_sum / total
    variance = sq_sum / total - mean**2
    std = variance.clamp(min=1e-6).sqrt()

    np.savez(
        path,
        mean=mean.cpu().numpy(),
        std=std.cpu().numpy(),
    )
    return path


def load_latent_stats(
    path: str | Path = DEFAULT_STATS_PATH,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the stored per-channel mean and std, or raise if absent."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no latent statistics at {path}; fit them with fit_latent_stats"
        )
    data = np.load(path)
    return _to_tensor(data["mean"]).to(device), _to_tensor(data["std"]).to(device)


def normalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Map latents to zero mean and unit variance per channel."""

    shape = (1, -1, *([1] * (latents.dim() - 2)))
    return (latents - mean.view(shape)) / std.view(shape)


def denormalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Undo `normalize_latents` so the decoder sees the scale it was trained on."""

    shape = (1, -1, *([1] * (latents.dim() - 2)))
    return latents * std.view(shape) + mean.view(shape)
