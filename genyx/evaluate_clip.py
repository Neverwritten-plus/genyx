"""Score generated clips against their prompts with CLIP.

The epsilon-loss comparison in `genyx.evaluate` measures how much the prompt
changes the noise prediction. It is a weak signal: at high noise the latent
already carries most of the information, so a model that understands the
caption can still show a tiny loss gap.

This script asks the question the user actually cares about: does the clip
that was generated for "a person playing basketball" look more like that
caption than like the other captions it was not asked for? It samples one clip
per prompt, embeds every sampled frame with CLIP's vision tower and every
prompt with the text tower, and reports a retrieval score.

Usage:
    python3 -m genyx.evaluate_clip --unet genyx/checkpoints/cpu_base/diffusion_last.pt \
        --classes 8 --steps 8
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .config import get_config
from .diffusion.schedule import GaussianDiffusion
from .models.latent_stats import load_latent_stats
from .models.text_encoder import TextEncoder
from .models.unet3d import UNet3D
from .models.vae import VideoVAE
from .sample import (
    build_unet,
    build_vae,
    checkpoint_config,
    decode_latents,
    load_weights,
    sample_latents,
)
from .train_utils import pick_device, seed_everything
from .paths import default_path

DEFAULT_PROMPTS = [
    "a person applying eye makeup",
    "a person playing basketball",
    "a person swimming in a pool",
    "a person doing push ups",
    "a person riding a horse",
    "a person knitting",
    "a person playing guitar",
    "a person shooting a goal",
]


def clip_models(model_dir: str, device: torch.device):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_dir).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    return model, processor


def image_features(model, processor, frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """Embed a clip's frames and average them into one vector."""

    from PIL import Image

    with torch.no_grad():
        embeddings = []
        for index in range(0, frames.shape[0], 4):
            batch = frames[index : index + 4]
            images = [Image.fromarray(frame).resize((224, 224), Image.BICUBIC) for frame in batch]
            inputs = processor(images=images, return_tensors="pt").to(device)
            features = model.get_image_features(**inputs)
            embeddings.append(features.float().cpu())
        return torch.cat(embeddings).mean(0, keepdim=True)


def text_features(model, processor, prompts: list[str], device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        features = model.get_text_features(**inputs)
        return features.float().cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score GENYX clips against their prompts")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--config", default=None)
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--unet", default=default_path("genyx/checkpoints/cpu_base/diffusion_last.pt"))
    parser.add_argument("--clip", default=default_path("genyx/models/clip-vit-base-patch32"))
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompts", nargs="*", default=None)
    args = parser.parse_args()

    cfg = get_config(args.preset)
    if args.config:
        from .config import Config

        cfg = Config.load(args.config)

    vae_cfg = checkpoint_config(args.vae)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae
    unet_cfg = checkpoint_config(args.unet)
    if unet_cfg is not None:
        cfg.unet = unet_cfg.unet
        cfg.diffusion = unet_cfg.diffusion
        cfg.data = unet_cfg.data

    device = pick_device(args.device if args.device != "auto" else cfg.train.device)
    seed_everything(args.seed)

    vae = build_vae(cfg, device).eval()
    unet = build_unet(cfg, device).eval()
    load_weights(vae, args.vae, device)
    load_weights(unet, args.unet, device)

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    latent_mean, latent_std = load_latent_stats(device=device)

    prompts = args.prompts or DEFAULT_PROMPTS[: args.classes]
    model, processor = clip_models(args.clip, device)    caption_features = text_features(model, processor, prompts, device)
    caption_features = caption_features / caption_features.norm(dim=-1, keepdim=True)

    rows: list[list[float]] = []
    for index, prompt in enumerate(prompts):
        context = text_encoder.encode_to_device([prompt], device)
        latents = sample_latents(
            unet,
            diffusion,
            context,
            (1, cfg.vae.latent_channels, max(cfg.data.frames // cfg.vae.temporal_downsample, 1),
             max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
             max(cfg.data.resolution // cfg.vae.spatial_downsample, 1)),
            device,
            guidance=args.guidance,
            steps=args.steps,
            seed=args.seed + index,
            uncond_context=text_encoder.null_embedding.to(device),
        )
        with torch.no_grad():
            video = decode_latents(vae, latents, device, latent_mean, latent_std)
        frames = ((video[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy()

        features = image_features(model, processor, frames, device)
        features = features / features.norm(dim=-1, keepdim=True)
        scores = (features @ caption_features.T).squeeze(0).numpy()
        rows.append(scores.tolist())
        best = int(np.argmax(scores))
        print(
            f"[genyx] {prompt!r}: best match = {prompts[best]!r} "
            f"({scores[best]:.3f}, own caption {scores[index]:.3f})"
        )

    matrix = np.array(rows)
    correct = int((matrix.argmax(axis=1) == np.arange(len(prompts))).sum())
    ranks = [int((row > row[index]).sum()) + 1 for index, row in enumerate(matrix)]
    print(f"[genyx] retrieval accuracy: {correct}/{len(prompts)} "
          f"(mean rank {np.mean(ranks):.2f} of {len(prompts)})")
    print(f"[genyx] chance level would be {correct * 0 + 1}/{len(prompts)}")


if __name__ == "__main__":
    main()
