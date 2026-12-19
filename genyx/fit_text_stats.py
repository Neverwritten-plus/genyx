"""Fit the CLIP text normalisation statistics for the training captions.

The statistics are fitted on the captions of the training corpus and stored
next to the model. The script also reports diagnostics that show what the
normalisation did:

  * mean pairwise cosine between pooled caption embeddings — 1.0 means every
    caption looks identical to the model, which is exactly the failure that
    makes a text-to-video model ignore the prompt;
  * effective rank of the pooled caption matrix — how many independent
    directions the captions span;
  * class-transfer accuracy: a ridge regression from the text embedding to
    the video latent, scored by how well the predicted video belongs to the
    right action class. This is the closest offline proxy for "can the
    prompt tell the video model which video to make".
"""

from __future__ import annotations

import argparse

import torch

from .config import get_config
from .data.dataset import VideoClipDataset
from .models.text_encoder import DEFAULT_STATS_PATH, TextEncoder


def mean_pairwise_cosine(embeddings: torch.Tensor) -> float:
    """Average cosine similarity between distinct caption embeddings."""

    x = embeddings.flatten(start_dim=1).double()
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-8)
    similarity = x @ x.mT
    n = similarity.shape[0]
    return float((similarity.sum() - similarity.trace()) / max(n * (n - 1), 1))


def effective_rank(embeddings: torch.Tensor) -> float:
    """exp(entropy) of the eigenvalue spectrum of the embedding matrix."""

    x = embeddings.double()
    x = x - x.mean(dim=0, keepdim=True)
    spectrum = torch.linalg.svdvals(x)
    probabilities = spectrum / spectrum.sum().clamp(min=1e-12)
    entropy = -(probabilities * probabilities.log().clamp(min=-1e12)).sum()
    return float(entropy.exp())


def class_transfer_accuracy(
    encoder: TextEncoder,
    dataset: VideoClipDataset,
    vae,
    device: torch.device,
    limit: int = 1200,
) -> float:
    """Ridge regression from text embedding to video latent, scored by class."""

    captions = list(dict.fromkeys(dataset.captions))
    class_index = {caption: i for i, caption in enumerate(captions)}

    text = encoder.encode(captions)[:, 0].double()
    text = (text - text.mean(dim=0, keepdim=True)) / text.std(dim=0, keepdim=True).clamp(min=1e-6)

    clips = []
    labels = []
    step = max(1, len(dataset.samples) // limit)
    for index in range(0, len(dataset.samples), step):
        path, caption = dataset.samples[index]
        clip = dataset._read_clip(path, start=0)
        if clip is None:
            continue
        tensor = torch.from_numpy(clip).float().permute(3, 0, 1, 2) / 255.0
        clips.append(tensor * 2.0 - 1.0)
        labels.append(class_index[caption])
        if len(clips) >= limit:
            break

    with torch.no_grad():
        latents = []
        for start in range(0, len(clips), 16):
            batch = torch.stack(clips[start : start + 16]).to(device)
            latents.append(vae.encode(batch).flatten(start_dim=1).cpu().double())
        video = torch.cat(latents, dim=0)
    video = (video - video.mean(dim=0, keepdim=True)) / video.std(dim=0, keepdim=True).clamp(min=1e-6)
    labels = torch.tensor(labels)

    # Per-class video prototypes.
    prototypes = torch.zeros(len(captions), video.shape[1], dtype=video.dtype)
    for index in range(len(captions)):
        rows = video[labels == index]
        if rows.shape[0]:
            prototypes[index] = rows.mean(dim=0)

    # Ridge regression text -> prototype.
    xtx = text.T @ text + 1e-3 * torch.eye(text.shape[1], dtype=text.dtype)
    weights = torch.linalg.solve(xtx, text.T @ prototypes)
    predicted = (text @ weights).argmax(dim=1)

    correct = 0
    total = 0
    for index, caption in enumerate(captions):
        rows = (labels == index).nonzero().flatten()
        if rows.numel() == 0:
            continue
        correct += int((predicted[rows] == index).sum())
        total += int(rows.numel())
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit CLIP text statistics")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-transfer", action="store_true")
    args = parser.parse_args()

    cfg = get_config(args.preset)
    device = torch.device(args.device)

    dataset = VideoClipDataset(
        root=cfg.data.train_dir,
        resolution=cfg.data.resolution,
        frames=cfg.data.frames,
        frame_stride=cfg.data.frame_stride,
    )
    captions = list(dict.fromkeys(dataset.captions))
    print(f"[genyx] {len(captions)} unique captions from {len(dataset)} clips")

    encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir,
        model_name=cfg.text_encoder,
        device=device,
    )
    encoder.stats_path = DEFAULT_STATS_PATH

    raw_out, raw_mask = encoder._raw_embeddings(captions)
    lengths = raw_mask.sum(dim=1).clamp(min=1) - 1
    raw = raw_out[torch.arange(len(captions)), lengths]
    raw_cosine = mean_pairwise_cosine(raw)
    raw_rank = effective_rank(raw)

    path = encoder.fit_stats(captions, path=args.output or DEFAULT_STATS_PATH)
    encoded = encoder.encode(captions)
    normalised = encoded[:, 0]
    print(f"[genyx] wrote {path}")
    print(f"[genyx] pooled cosine   : raw={raw_cosine:.4f} normalised={mean_pairwise_cosine(normalised):.4f}")
    print(f"[genyx] effective rank   : raw={raw_rank:.2f} normalised={effective_rank(normalised):.2f}")

    if not args.skip_transfer:
        from .sample import build_vae, load_weights

        vae = build_vae(cfg, device).eval()
        try:
            load_weights(vae, "genyx/checkpoints/vae_last.pt", device)
        except Exception as error:
            print(f"[genyx] skipping transfer check, no VAE checkpoint: {error}")
        else:
            accuracy = class_transfer_accuracy(encoder, dataset, vae, device)
            print(f"[genyx] class-transfer accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
