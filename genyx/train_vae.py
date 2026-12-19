"""Train the GENYX video VAE (stage 1).

The VAE compresses clips to a latent grid that the diffusion model then works
in. It is trained first because the diffusion stage is only stable on a
well-behaved latent space.

Usage:
    python3 -m genyx.train_vae --preset cpu_tiny
    python3 -m genyx.train_vae --preset gpu_base --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import get_config
from .data.dataset import SyntheticVideoDataset, VideoClipDataset
from .models.losses import build_perceptual_loss
from .models.vae import VideoVAE
from .train_utils import (
    autocast,
    EMA,
    Timer,
    format_metrics,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    seed_everything,
    cosine_lr,
    make_scaler,
    warmup_lr,
    write_jsonl,
)
from .training_reliability import CheckpointStore, rng_state


def build_dataset(cfg, synthetic: bool):
    if synthetic:
        return SyntheticVideoDataset(
            length=cfg.data.samples_per_epoch,
            resolution=cfg.data.resolution,
            frames=cfg.data.frames,
        )
    return VideoClipDataset(
        root=cfg.data.train_dir,
        resolution=cfg.data.resolution,
        frames=cfg.data.frames,
        frame_stride=cfg.data.frame_stride,
        max_clips_per_video=cfg.data.max_clips_per_video,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="cpu_tiny")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", default=None, help="path to a config JSON")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="wall-clock budget for the run; it stops cleanly when exceeded",
    )
    parser.add_argument("--resolution", type=int, default=None, help="training resolution")
    parser.add_argument("--frames", type=int, default=None, help="frames per clip")
    parser.add_argument(
        "--train-dir",
        default=None,
        help="directory of training videos (overrides the config's train_dir)",
    )
    parser.add_argument(
        "--perceptual",
        default=None,
        choices=("none", "grad", "vgg"),
        help="the perceptual loss to train the decoder with",
    )
    parser.add_argument(
        "--perceptual-weight",
        type=float,
        default=None,
        help="how much weight the perceptual loss carries",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = get_config(args.preset) if not args.config else get_config(args.preset)
    if args.config:
        from .config import Config

        cfg = Config.load(args.config)
    if args.steps is not None:
        cfg.train.max_steps = args.steps
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.max_seconds is not None:
        cfg.train.max_seconds = args.max_seconds
    if args.resolution is not None:
        cfg.data.resolution = args.resolution
    if args.frames is not None:
        cfg.data.frames = args.frames
    if args.train_dir is not None:
        cfg.data.train_dir = args.train_dir
    if args.perceptual is not None:
        cfg.train.perceptual_kind = args.perceptual
        if args.perceptual_weight is None and args.perceptual != "none":
            cfg.train.perceptual_weight = 1.0
    if args.perceptual_weight is not None:
        cfg.train.perceptual_weight = args.perceptual_weight
    if args.output:
        cfg.train.checkpoint_dir = args.output

    seed_everything(cfg.train.seed)
    device = pick_device(args.device if args.device != "auto" else cfg.train.device)
    print(f"[genyx] training VAE on {device}")

    dataset = build_dataset(cfg, args.synthetic)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        drop_last=True,
    )
    print(f"[genyx] {len(dataset)} clips, batch {cfg.train.batch_size}")

    model = VideoVAE(
        in_channels=cfg.vae.in_channels,
        latent_channels=cfg.vae.latent_channels,
        base_channels=cfg.vae.base_channels,
        channel_multipliers=cfg.vae.channel_multipliers,
        num_res_blocks=cfg.vae.num_res_blocks,
        spatial_downsample=cfg.vae.spatial_downsample,
        temporal_downsample=cfg.vae.temporal_downsample,
        groups=cfg.vae.groups,
    ).to(device)
    print(f"[genyx] VAE parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    ema = EMA(model, cfg.train.ema_decay)
    scaler = make_scaler(device, cfg.train.mixed_precision)
    if cfg.train.mixed_precision:
        print(f"[genyx] mixed precision: {scaler.is_enabled()}")

    perceptual = None
    if cfg.train.perceptual_weight > 0:
        perceptual = build_perceptual_loss(cfg.train.perceptual_kind, device)
        if perceptual is None:
            print("[genyx] no perceptual loss available; training on the pixel loss alone")
        else:
            print(
                f"[genyx] perceptual loss: {cfg.train.perceptual_kind} "
                f"(weight {cfg.train.perceptual_weight})"
            )

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    log_path = ckpt_dir / "vae_train.jsonl"
    store = CheckpointStore(ckpt_dir, prefix="vae")
    start_step = 0
    if args.resume and Path(args.resume).exists():
        start_step, restored = store.load(
            model, Path(args.resume), ema=ema, optimizer=optimizer, map_location=device
        )
        print(f"[genyx] resumed from step {start_step}")
        if restored:
            print("[genyx] the random stream was restored with the checkpoint")

    step = start_step
    timer = Timer()
    running: dict[str, float] = {}
    done = False
    while not done:
        for batch in loader:
            if step >= cfg.train.max_steps:
                done = True
                break

            # A wall-clock budget keeps a long CPU run from monopolising the
            # machine: the development server and the GPU work need the cores.
            if cfg.train.max_seconds > 0 and timer.elapsed > cfg.train.max_seconds:
                print(
                    f"[genyx] wall-clock budget of {cfg.train.max_seconds:.0f}s reached "
                    f"at step {step}; stopping cleanly",
                    flush=True,
                )
                done = True
                break

            lr = cosine_lr(
                step, cfg.train.lr, cfg.train.warmup_steps, cfg.train.max_steps
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            video = batch["video"].to(device)
            with autocast(device, cfg.train.mixed_precision):
                loss, metrics = model.loss(
                    video,
                    perceptual_fn=perceptual,
                    perceptual_weight=cfg.train.perceptual_weight,
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            step += 1
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if step % cfg.train.log_every == 0:
                avg = {k: v / cfg.train.log_every for k, v in running.items()}
                running = {}
                elapsed = timer.elapsed
                print(
                    f"[genyx] step {step}/{cfg.train.max_steps} "
                    f"{format_metrics(avg)} lr={lr:.2e} "
                    f"{elapsed:.0f}s ({step/max(elapsed,1e-6):.2f} it/s)",
                    flush=True,
                )
                write_jsonl(log_path, {"step": step, **avg, "lr": lr, "elapsed": elapsed})

            if step % cfg.train.save_every == 0:
                store.save(
                    model,
                    step=step,
                    ema=ema,
                    optimizer=optimizer,
                    config=cfg.to_dict(),
                    score=-running.get("l1", 0.0) if running else None,
                    rng=rng_state(),
                )
                print(f"[genyx] saved checkpoint at step {step}", flush=True)

    store.save(
        model,
        step=step,
        ema=ema,
        optimizer=optimizer,
        config=cfg.to_dict(),
        rng=rng_state(),
    )
    print(f"[genyx] done in {timer.elapsed:.0f}s -> {store.latest_path}")


if __name__ == "__main__":
    main()
