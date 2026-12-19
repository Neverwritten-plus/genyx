"""Check that a diffusion checkpoint actually predicts noise.

A checkpoint can be *saved* and still be useless. The failure mode that
matters here is a checkpoint whose noise prediction is worse than the
trivial predictor — predicting zero — which happens when the weights have
drifted away from the latent distribution they were trained on. Nothing
downstream would notice: the sampler would still produce a file, the
evaluation would still report numbers, and the only symptom would be
that the videos are noise.

So the check is direct and cheap: encode a handful of real clips with the
VAE the checkpoint was trained with, add the noise the diffusion process
would have added, and measure how close the checkpoint's prediction is to
the true noise. A healthy model scores well below 1.0 (the score of the
trivial predictor); a broken one scores above it.

The clips go through the dataset's own pipeline — the same crop, resize and
augmentation the training run used — because the numbers are only
comparable when the input is the same input the model was trained on.

Usage:
    python3 -m genyx.check_checkpoint \
        --unet genyx/checkpoints/diffusion_last.pt \
        --vae genyx/checkpoints/vae_last.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import Config, get_config
from .data.dataset import VideoClipDataset
from .diffusion.schedule import GaussianDiffusion
from .models.text_encoder import TextEncoder
from .sample import build_unet, build_vae, checkpoint_config, load_weights
from .train_utils import pick_device, seed_everything
from .paths import default_path


def default_dataset(
    cfg: Config,
    root: str | Path | None = None,
    deterministic: bool = True,
) -> VideoClipDataset:
    """The clips the checkpoint is measured on.

    The corpus the model was trained on is the default, because a
    checkpoint that cannot predict the noise on the data it was trained on
    is broken in a way that matters, whatever it does on unseen footage.

    The clips are read **deterministically** by default. The training
    dataset randomises the temporal crop and the augmentation so that
    every epoch sees something different, which is right for training and
    wrong for measurement: two checkpoints have to be measured on the same
    clips, or the difference between them is the difference between two
    random crops.

    A checkpoint trained on Kaggle carries the Kaggle path in its config,
    and that path does not exist on this machine, so a local corpus is
    used instead. The clips are the same kind of data, which is what the
    measurement needs.
    """

    if root is None:
        root = resolve_corpus_root(cfg)

    return VideoClipDataset(
        root=root,
        resolution=cfg.data.resolution,
        frames=cfg.data.frames,
        frame_stride=cfg.data.frame_stride,
        deterministic=deterministic,
    )


def resolve_corpus_root(cfg: Config, root: str | Path | None = None) -> Path:
    """The directory of clips every checkpoint is measured on.

    Two tools that measure different corpora produce numbers that cannot be
    compared, which is exactly how a checkpoint that scores 0.44 on its own
    clips ends up next to a 0.92 in a table. The root therefore comes from
    the *checkpoint's* configuration rather than from whichever preset the
    comparison script was started with, and it is resolved in one place so
    that both tools agree.
    """

    if root is not None:
        return Path(root)

    candidate = Path(cfg.data.train_dir)
    if candidate.exists():
        return candidate

    local = _local_corpus()
    print(f"[genyx] {candidate} does not exist here; measuring on {local}")
    return local


def _local_corpus() -> Path:
    """The local copy of the corpus, wherever it happens to be."""

    here = Path(__file__).resolve().parent
    for candidate in (
        here / "data" / "extracted" / "UCF101_subset" / "train",
        here / "data" / "extracted" / "UCF-101",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "no local corpus found; pass --data with the directory of videos"
    )


def epsilon_mse(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int = 10,
    timesteps: tuple[int, ...] | None = None,
    seed: int = 0,
    latent_stats=None,
) -> dict:
    """The noise-prediction error of a checkpoint on real clips.

    For every clip the same noise is added at every timestep and the
    model's prediction is compared with it. The score of the trivial
    predictor — predicting zero noise — is 1.0, because the noise has unit
    variance, so a score below 1.0 means the checkpoint is doing
    something and a score above 1.0 means it is worse than doing nothing.
    """

    from .evaluate import encode_latents, resolve_latent_stats

    if latent_stats is None:
        latent_stats = resolve_latent_stats(device)

    indices = _distinct_indices(dataset, count)
    items = [dataset[i] for i in indices]
    captions = [dataset.samples[i][1] for i in indices]

    video = torch.stack([item["video"] for item in items])
    latents = encode_latents(vae, video, device, latent_stats, True)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(latents.shape, generator=generator).to(device)
    context = text_encoder.encode_to_device(captions, device)

    if timesteps is None:
        timesteps = (
            max(diffusion.timesteps // 20, 1),
            diffusion.timesteps // 4,
            diffusion.timesteps // 2,
            (diffusion.timesteps * 3) // 4,
        )

    results = {}
    for step in timesteps:
        t = torch.full((len(items),), int(step), device=device, dtype=torch.long)
        with torch.no_grad():
            noisy = diffusion.q_sample(latents, t, noise)
            prediction = unet(noisy, t, context)
            error = (prediction - noise) ** 2
            per_sample = error.flatten(start_dim=1).mean(dim=1)
            predicted_std = float(prediction.std())

        results[int(step)] = {
            "mse": float(per_sample.mean()),
            "stderr": float(per_sample.std() / max(per_sample.numel(), 1) ** 0.5),
            "predicted_std": predicted_std,
            "noise_std": float(noise.std()),
            "clips": len(items),
        }

    mean_mse = sum(value["mse"] for value in results.values()) / len(results)
    worst = max(value["mse"] for value in results.values())
    return {
        "by_timestep": {str(k): v for k, v in results.items()},
        "mean_mse": mean_mse,
        "worst_mse": worst,
        "clips": len(items),
        "captions": captions,
        # A checkpoint that cannot beat the trivial predictor is broken.
        "healthy": bool(mean_mse < 1.0),
    }


def _distinct_indices(dataset, count: int) -> list[int]:
    """Indices of clips with distinct captions, so the test is not trivial."""

    from .data.captions import action_name

    seen: set[str] = set()
    picked: list[int] = []
    for index, (path, caption) in enumerate(dataset.samples):
        try:
            key = action_name(path)
        except Exception:
            key = caption
        if key in seen:
            continue
        seen.add(key)
        picked.append(index)
        if len(picked) >= count:
            break
    if not picked:
        picked = list(range(min(count, len(dataset.samples))))
    return picked


def check(
    unet_path: str,
    vae_path: str,
    preset: str = "cpu_base",
    data_root: str | None = None,
    count: int = 10,
    seed: int = 0,
    device: str = "auto",
    timesteps: tuple[int, ...] | None = None,
) -> dict:
    """Measure a checkpoint and say whether it is healthy."""

    cfg = get_config(preset)
    vae_cfg = checkpoint_config(vae_path)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae
    unet_cfg = checkpoint_config(unet_path)
    if unet_cfg is not None:
        cfg.unet = unet_cfg.unet
        cfg.diffusion = unet_cfg.diffusion
        cfg.data = unet_cfg.data

    device = pick_device(device if device != "auto" else cfg.train.device)
    seed_everything(0)

    vae = build_vae(cfg, device).eval()
    unet = build_unet(cfg, device).eval()
    load_weights(vae, vae_path, device)
    load_weights(unet, unet_path, device)

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    dataset = default_dataset(cfg, data_root)
    report = epsilon_mse(
        unet,
        vae,
        text_encoder,
        diffusion,
        dataset,
        device,
        count=count,
        timesteps=timesteps,
        seed=seed,
    )
    report["unet"] = unet_path
    report["vae"] = vae_path
    report["device"] = str(device)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check that a diffusion checkpoint predicts noise"
    )
    parser.add_argument("--unet", default=default_path("genyx/checkpoints/diffusion_last.pt"))
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--data", default=None, help="the corpus to measure on")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--timesteps", default=None, help="e.g. 10,50,100,150")
    parser.add_argument("--output", default=None, help="write the report as JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when the checkpoint is unhealthy",
    )
    args = parser.parse_args()

    timesteps = None
    if args.timesteps:
        timesteps = tuple(int(value) for value in args.timesteps.split(","))

    report = check(
        unet_path=args.unet,
        vae_path=args.vae,
        preset=args.preset,
        data_root=args.data,
        count=args.count,
        seed=args.seed,
        device=args.device,
        timesteps=timesteps,
    )

    print(f"\n[genyx] checkpoint: {args.unet}")
    print(f"[genyx] clips: {report['clips']}")
    for step, values in sorted(
        report["by_timestep"].items(), key=lambda kv: int(kv[0])
    ):
        print(
            f"  t={step:>4}  mse={values['mse']:.4f} +/- {values['stderr']:.4f} "
            f"(trivial = 1.0000)  pred_std={values['predicted_std']:.3f} "
            f"noise_std={values['noise_std']:.3f}"
        )
    print(f"  mean mse : {report['mean_mse']:.4f}")
    print(f"  worst mse: {report['worst_mse']:.4f}")
    if report["healthy"]:
        print("  -> healthy: the checkpoint beats the trivial predictor")
    else:
        print("  -> BROKEN: the checkpoint is worse than predicting zero noise")

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(f"[genyx] wrote {args.output}")

    if args.strict and not report["healthy"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
