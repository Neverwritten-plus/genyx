"""Cache the autoencoder's latents so diffusion training stops re-encoding.

The diffusion stage never trains the VAE: it denoises whatever the frozen
encoder produces. Re-encoding every clip on every step is therefore pure
overhead — on this machine about a sixth of a second per step, and roughly a
third of a step once the video decode is counted too. Encoding the corpus once
and reading the cached latents removes both.

The cache is a single tensor of normalised latents plus the captions they were
paired with, and a small metadata block that records the encoder and the
dataset shape that produced it. A cache whose metadata does not match the
current run is ignored and rebuilt, so a retrained VAE or a change of
resolution can never silently poison training with stale latents.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from ..models.latent_stats import normalize_latents

CACHE_VERSION = 1


def _fingerprint(path: str | Path) -> str:
    """A cheap identity for a file: its path, size and modification time."""

    probe = Path(path)
    if not probe.exists():
        return "missing"
    stat = probe.stat()
    return f"{probe.resolve()}:{stat.st_size}:{int(stat.st_mtime)}"


def cache_meta(
    cfg,
    *,
    vae_path: str | Path,
    latent_stats_path: str | Path,
) -> dict:
    """The metadata a cache must match to be reused.

    Anything that changes the latents — the encoder weights, the
    normalisation statistics, or the clip shape — is folded in here.
    """

    return {
        "version": CACHE_VERSION,
        "vae": _fingerprint(vae_path),
        "latent_stats": _fingerprint(latent_stats_path),
        "resolution": int(cfg.data.resolution),
        "frames": int(cfg.data.frames),
        "frame_stride": int(cfg.data.frame_stride),
        "max_clips_per_video": int(cfg.data.max_clips_per_video),
        "train_dir": str(cfg.data.train_dir),
    }


def cache_path_for(cfg) -> Path:
    """Where the cache for this preset and clip shape lives."""

    name = f"latents_{cfg.name}_{cfg.data.resolution}x{cfg.data.frames}_s{cfg.data.frame_stride}.pt"
    return Path(cfg.data.cache_dir) / name


class LatentCacheDataset(Dataset):
    """A dataset of pre-encoded, normalised latents and their captions."""

    def __init__(self, latents: torch.Tensor, captions: list[str]):
        if latents.dim() != 5:
            raise ValueError(
                f"cached latents must be (N, C, T, H, W); got {tuple(latents.shape)}"
            )
        if latents.shape[0] != len(captions):
            raise ValueError(
                f"{latents.shape[0]} latents but {len(captions)} captions"
            )
        self.latents = latents
        self.captions = list(captions)

    def __len__(self) -> int:
        return self.latents.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return {"latent": self.latents[index], "caption": self.captions[index]}


def load_latent_cache(path: str | Path, meta: dict) -> LatentCacheDataset | None:
    """Return the cache at `path` when its metadata matches `meta`, else None."""

    probe = Path(path)
    if not probe.exists():
        return None
    try:
        payload = torch.load(probe, map_location="cpu", weights_only=False)
    except Exception as error:  # a corrupt cache is a miss, not a crash
        print(f"[genyx] could not read the latent cache {probe}: {error}", flush=True)
        return None
    if not isinstance(payload, dict) or payload.get("meta") != meta:
        return None
    latents = payload.get("latents")
    captions = payload.get("captions")
    if latents is None or captions is None:
        return None
    return LatentCacheDataset(latents, captions)


def build_latent_cache(
    vae,
    dataset,
    device: torch.device,
    path: str | Path,
    meta: dict,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    batch_size: int = 8,
    num_workers: int = 0,
    log=print,
) -> LatentCacheDataset:
    """Encode every clip once and write the normalised latents to disk.

    The clips are read in batches, with the dataset workers doing the decoding
    in parallel, then encoded in one pass on the frozen VAE. Each index gets a
    fixed crop (the dataset is put in deterministic mode for the build) so the
    cache is reproducible and a rebuild yields the same latents.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    was_deterministic = getattr(dataset, "deterministic", None)
    if was_deterministic is not None:
        dataset.deterministic = True

    mean = latent_mean.detach().to("cpu").float()
    std = latent_std.detach().to("cpu").float()

    loader = DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=max(0, num_workers),
        drop_last=False,
    )

    chunks: list[torch.Tensor] = []
    captions: list[str] = []
    vae.eval()
    try:
        with torch.no_grad():
            for index, batch in enumerate(loader):
                video = batch["video"].to(device)
                latents = vae.encode(video).float().cpu()
                latents = normalize_latents(latents, mean, std)
                chunks.append(latents)
                captions.extend(str(caption) for caption in batch["caption"])
                if index % 25 == 0:
                    log(f"[genyx] encoding latents: {len(captions)}/{len(dataset)}")
    finally:
        if was_deterministic is not None:
            dataset.deterministic = was_deterministic

    if not chunks:
        raise ValueError("no clips were available to encode into a latent cache")

    latents = torch.cat(chunks, dim=0)
    payload = {
        "version": CACHE_VERSION,
        "meta": meta,
        "latents": latents,
        "captions": captions,
    }
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise

    log(f"[genyx] wrote {tuple(latents.shape)} of latents to {path}")
    return LatentCacheDataset(latents, captions)
