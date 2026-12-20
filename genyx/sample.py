"""Sample videos from GENYX: text prompt -> latent diffusion -> decoded clip.

This is the inference entry point. It loads the stage-1 VAE and the stage-2
diffusion U-Net (preferring the EMA weights, which are smoother and give
better samples), runs a DDIM reverse process with classifier-free guidance,
decodes the latent to pixels and writes an MP4/WebM.

Usage:
    python3 -m genyx.sample --prompt "a bouncing ball" --steps 50
    python3 -m genyx.sample --prompt "Basketball Dunk" --guidance 3.0 --seed 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import Config, get_config
from .diffusion.schedule import GaussianDiffusion
from .media import upscale_frames, write_video
from .models.latent_stats import (
    DEFAULT_STATS_PATH,
    denormalize_latents,
    load_latent_stats,
    normalize_latents,
)
from .models.text_encoder import TextEncoder
from .models.unet3d import UNet3D
from .models.vae import VideoVAE
from .train_utils import pick_device, seed_everything
from .paths import default_path


def build_vae(cfg: Config, device: torch.device) -> VideoVAE:
    return VideoVAE(
        in_channels=cfg.vae.in_channels,
        latent_channels=cfg.vae.latent_channels,
        base_channels=cfg.vae.base_channels,
        channel_multipliers=cfg.vae.channel_multipliers,
        num_res_blocks=cfg.vae.num_res_blocks,
        spatial_downsample=cfg.vae.spatial_downsample,
        temporal_downsample=cfg.vae.temporal_downsample,
        groups=cfg.vae.groups,
    ).to(device)


def build_unet(cfg: Config, device: torch.device) -> UNet3D:
    return UNet3D(
        in_channels=cfg.vae.latent_channels,
        out_channels=cfg.vae.latent_channels,
        model_channels=cfg.unet.model_channels,
        channel_multipliers=cfg.unet.channel_multipliers,
        num_res_blocks=cfg.unet.num_res_blocks,
        attention_levels=cfg.unet.attention_levels,
        num_heads=cfg.unet.num_heads,
        context_dim=cfg.unet.context_dim or 512,
        dropout=cfg.unet.dropout,
        groups=cfg.unet.groups,
        text_init_std=getattr(cfg.unet, "text_init_std", 0.02),
    ).to(device)


def load_weights(
    model: torch.nn.Module,
    path: str | Path,
    device: torch.device,
    use_ema: bool = True,
    ema_weight: float = 1.0,
) -> int:
    """Load a checkpoint into `model`, preferring the EMA weights when present.

    The EMA is only used when it can be trusted. A checkpoint written before
    the warmup schedule carries an average that still contains a large share
    of the random initialisation; sampling from it produces coloured noise
    even when the raw weights are good. Those checkpoints fall back to the raw
    weights.

    `ema_weight` blends the two: 1.0 is the pure EMA, 0.0 the raw weights, and
    anything between interpolates them. On a short CPU run the EMA can be
    oversmoothed — sharper, if noisier, samples come from leaning towards the
    raw weights — so the blend is exposed rather than fixed.
    """

    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload.get("model")

    ema_state = payload.get("ema")
    if use_ema and ema_state:
        if "shadow" in ema_state:
            steps = int(ema_state.get("steps", 0))
            if steps >= 50:
                shadow = ema_state["shadow"]
                weight = max(0.0, min(1.0, float(ema_weight)))
                if weight >= 1.0:
                    state = shadow
                elif weight <= 0.0:
                    pass
                else:
                    blended = {}
                    for key, value in state.items():
                        if (
                            key in shadow
                            and value.is_floating_point()
                            and shadow[key].shape == value.shape
                        ):
                            blended[key] = (
                                weight * shadow[key].detach().float()
                                + (1.0 - weight) * value.detach().float()
                            ).to(value.dtype)
                        else:
                            blended[key] = value
                    state = blended
            else:
                print(f"[genyx] EMA of {path} has only {steps} steps, using raw weights")
        else:
            print(f"[genyx] EMA of {path} predates the warmup schedule, using raw weights")

    if state is None:
        raise ValueError(f"checkpoint {path} has no usable weights")
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        print(f"[genyx] checkpoint {path} is missing keys: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"[genyx] checkpoint {path} has unused keys: {result.unexpected_keys}")
    return int(payload.get("step", 0))


def latent_shape(cfg: Config, batch: int = 1, frames: int | None = None) -> tuple[int, ...]:
    video_frames = frames if frames is not None else cfg.data.frames
    frames = max(video_frames // cfg.vae.temporal_downsample, 1)
    size = max(cfg.data.resolution // cfg.vae.spatial_downsample, 1)
    return (batch, cfg.vae.latent_channels, frames, size, size)


def sample_latents(
    unet: UNet3D,
    diffusion: GaussianDiffusion,
    context: torch.Tensor,
    shape: tuple[int, ...],
    device: torch.device,
    guidance: float = 3.0,
    steps: int = 50,
    seed: int = 0,
    uncond_context: torch.Tensor | None = None,
    init_latents: torch.Tensor | None = None,
    strength: float = 1.0,
) -> torch.Tensor:
    """Run the reverse diffusion process with classifier-free guidance."""

    torch.manual_seed(seed)
    return diffusion.ddim_sample(
        unet,
        shape,
        device,
        context=context,
        guidance_scale=guidance,
        steps=steps,
        progress=True,
        uncond_context=uncond_context,
        init_latents=init_latents,
        strength=strength,
    )


def image_to_latents(
    image_path: str | Path,
    vae: VideoVAE,
    device: torch.device,
    resolution: int,
    frames: int,
    latent_mean: torch.Tensor | None = None,
    latent_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode a still frame into a latent clip of that frame.

    The frame is repeated across the clip so the latent carries no motion;
    the sampler is what puts the motion in. The image is resized to the
    model's training resolution rather than being cropped, so the whole
    frame survives even when the aspect ratio does not match.
    """

    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    image = image.resize((resolution, resolution), Image.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)  # (3, H, W)
    clip = tensor.unsqueeze(0).unsqueeze(2).repeat(1, 1, frames, 1, 1)
    clip = clip.to(device)
    with torch.no_grad():
        latents = vae.encode(clip)
    latents = latents.float()
    if latent_mean is not None and latent_std is not None:
        latents = normalize_latents(latents, latent_mean, latent_std)
    return latents


def decode_latents(
    vae,
    latents: torch.Tensor,
    device: torch.device,
    latent_mean: torch.Tensor | None = None,
    latent_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Turn diffusion-space latents into pixels.

    The diffusion model works in *normalised* latent space — the trainer
    subtracts the per-channel mean and divides by the standard deviation
    before the U-Net sees a latent — so the sampled latents have to be put
    back into the VAE's own space before the decoder is asked for pixels.
    Forgetting this step decodes a distribution the decoder has never seen,
    and the result is a washed-out, grey-ish clip that no metric can make
    sense of.

    Every decode path goes through this function so the transform is applied
    in exactly one place.
    """

    latents = latents.float()
    if latent_mean is not None and latent_std is not None:
        latents = denormalize_latents(latents, latent_mean, latent_std)
    with torch.no_grad():
        return vae.decode(latents)


def decode_latents_with_stats(
    vae,
    latents: torch.Tensor,
    device: torch.device,
    stats_path: str | Path | None = None,
) -> torch.Tensor:
    """Decode with the statistics stored next to the model."""

    mean, std = load_latent_stats(stats_path or DEFAULT_STATS_PATH, device)
    return decode_latents(vae, latents, device, mean, std)


def checkpoint_config(path: str | Path) -> Config | None:
    """Rebuild the config a checkpoint was trained with, when it carries one."""

    if not Path(path).exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw = payload.get("config")
    if not isinstance(raw, dict) or not raw:
        return None
    try:
        return Config.from_dict(raw)
    except (TypeError, KeyError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a video from GENYX")
    parser.add_argument("--prompt", required=True, help="text prompt")
    parser.add_argument("--preset", default="cpu_tiny")
    parser.add_argument("--config", default=None, help="path to a config JSON")
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--unet", default=default_path("genyx/checkpoints/diffusion_last.pt"))
    parser.add_argument("--output", default=default_path("genyx/samples/output.mp4"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--guidance", type=float, default=3.0, help="CFG scale")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="number of video frames to generate (rounded to the VAE temporal grid)",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="Lanczos upscale factor applied to the decoded frames",
    )
    parser.add_argument(
        "--start-image",
        default=None,
        help="a still frame the clip starts from (image-to-video)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.7,
        help="with --start-image, how much of the frame may change (0..1)",
    )
    parser.add_argument("--no-ema", action="store_true", help="use raw weights, not EMA")
    parser.add_argument(
        "--allow-random-weights",
        action="store_true",
        help="sample even when a checkpoint is missing (the output is noise)",
    )
    parser.add_argument(
        "--ema-weight",
        type=float,
        default=1.0,
        help="blend of EMA (1.0) and raw (0.0) weights; ignored with --no-ema",
    )
    args = parser.parse_args()

    cfg = get_config(args.preset)
    if args.config:
        cfg = Config.load(args.config)

    # A checkpoint always wins over the preset: otherwise the U-Net would be
    # built with mismatched channel widths and every weight would be dropped.
    # The two stages can be trained under different presets, so each section is
    # taken from the checkpoint that owns it.
    vae_cfg = checkpoint_config(args.vae)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae

    unet_cfg = checkpoint_config(args.unet)
    if unet_cfg is not None:
        cfg.unet = unet_cfg.unet
        cfg.diffusion = unet_cfg.diffusion
        cfg.data = unet_cfg.data
        cfg.text_encoder = unet_cfg.text_encoder
        cfg.text_encoder_dir = unet_cfg.text_encoder_dir

    seed_everything(args.seed)
    device = pick_device(args.device if args.device != "auto" else cfg.train.device)

    vae = build_vae(cfg, device).eval()
    unet = build_unet(cfg, device).eval()

    missing = [
        label
        for label, path in (("VAE", args.vae), ("diffusion U-Net", args.unet))
        if not Path(path).exists()
    ]
    if missing and not args.allow_random_weights:
        raise SystemExit(
            "[genyx] no checkpoint found for: "
            + ", ".join(missing)
            + ". Sampling with random weights produces coloured noise, not a "
            "clip. Pass --allow-random-weights if that is what you want."
        )

    if Path(args.vae).exists():
        step = load_weights(vae, args.vae, device, use_ema=not args.no_ema, ema_weight=args.ema_weight)
        print(f"[genyx] loaded VAE (step {step})")
    else:
        print(f"[genyx] WARNING: no VAE checkpoint at {args.vae}, using random weights")

    if Path(args.unet).exists():
        step = load_weights(unet, args.unet, device, use_ema=not args.no_ema, ema_weight=args.ema_weight)
        print(f"[genyx] loaded diffusion U-Net (step {step})")
    else:
        print(f"[genyx] WARNING: no diffusion checkpoint at {args.unet}, using random weights")

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    context = text_encoder.encode_to_device([args.prompt] * args.batch, device)

    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    video_frames = args.frames or cfg.data.frames
    video_frames = max(video_frames // cfg.vae.temporal_downsample, 1) * cfg.vae.temporal_downsample

    print(
        f"[genyx] sampling {args.prompt!r} ({args.steps} steps, cfg {args.guidance}, "
        f"{video_frames} frames at {args.fps} fps)"
    )
    latent_mean, latent_std = load_latent_stats(device=device)

    shape = latent_shape(cfg, args.batch, video_frames)
    init_latents = None
    if args.start_image:
        init_latents = image_to_latents(
            args.start_image,
            vae,
            device,
            cfg.data.resolution,
            video_frames,
            latent_mean,
            latent_std,
        )
        if init_latents.shape[0] == 1 and args.batch > 1:
            init_latents = init_latents.repeat(args.batch, 1, 1, 1, 1)
        print(
            f"[genyx] starting from {args.start_image} "
            f"(strength {args.strength:.2f})"
        )

    latents = sample_latents(
        unet,
        diffusion,
        context,
        shape,
        device,
        guidance=args.guidance,
        steps=args.steps,
        seed=args.seed,
        uncond_context=text_encoder.null_embedding.to(device),
        init_latents=init_latents,
        strength=args.strength,
    )

    video = decode_latents(vae, latents, device, latent_mean, latent_std)
    video = ((video + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
    # (B, 3, T, H, W) -> (B, T, H, W, 3)
    frames = video.permute(0, 2, 3, 4, 1).cpu().numpy()

    for index, clip in enumerate(frames):
        out_path = Path(args.output)
        if args.batch > 1:
            out_path = out_path.with_name(f"{out_path.stem}_{index}{out_path.suffix}")
        scaled = upscale_frames(clip, args.scale)
        written = write_video(out_path, scaled, fps=args.fps)
        print(f"[genyx] wrote {written}")


if __name__ == "__main__":
    main()
