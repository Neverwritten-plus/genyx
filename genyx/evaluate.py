"""Measure how well a GENYX checkpoint actually uses its text conditioning.

A diffusion model can reach a low noise-prediction loss while ignoring the
prompt completely — it has simply learned the marginal distribution of the
dataset. This script separates those two cases by comparing the loss against
the *correct* caption, a *mismatched* caption and no caption at all. A model
that reads the prompt scores strictly better on the correct caption.

It also writes sample contact sheets so the visual result can be inspected.

Usage:
    python3 -m genyx.evaluate --preset cpu_base --unet genyx/checkpoints/diffusion_last.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import Config, get_config
from .data.dataset import VideoClipDataset
from .diffusion.schedule import GaussianDiffusion
from .media import save_frame_grid, write_video
from .models.latent_stats import (
    DEFAULT_STATS_PATH,
    load_latent_stats,
    normalize_latents,
)
from .models.text_encoder import TextEncoder
from .models.unet3d import UNet3D
from .models.vae import VideoVAE
from .sample import build_unet, build_vae, decode_latents, load_weights, sample_latents
from .paths import default_path


def build_vae_model(cfg: Config, device: torch.device) -> VideoVAE:
    return build_vae(cfg, device)


def resolve_latent_stats(
    device: torch.device, path: str | Path | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The per-channel latent statistics the diffusion model was trained on.

    Training normalises the VAE's latents before the U-Net sees them
    (`train_diffusion.py`), so an evaluation that feeds *raw* latents to the
    same U-Net measures the model on an input distribution it was never
    trained for. The statistics live next to the code in
    `genyx/models/latent_stats.npz`, so they are available without a
    checkpoint and are used by default.
    """

    stats_path = Path(path) if path else DEFAULT_STATS_PATH
    if not stats_path.exists():
        return None
    return load_latent_stats(stats_path, device)


def encode_latents(
    vae,
    video: torch.Tensor,
    device: torch.device,
    latent_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Encode clips and put the latents in the space the U-Net expects."""

    with torch.no_grad():
        latents = vae.encode(video.to(device)).float()
    if normalize and latent_stats is not None:
        mean, std = latent_stats
        latents = normalize_latents(
            latents, mean.to(latents.device), std.to(latents.device)
        )
    return latents


def _action_key(path, caption: str) -> str:
    """The action a clip shows, used to keep the candidate set meaningful."""

    try:
        from .data.captions import action_name

        return action_name(path)
    except Exception:
        return caption


def pick_distinct(
    dataset: VideoClipDataset, count: int, clips_per_class: int = 1
) -> list[int]:
    """Indices of videos with distinct captions, spread across the corpus.

    With the descriptive captions every clip has its own caption, so
    "distinct caption" would mean "distinct clip" and the retrieval test
    would compare ten near-identical prompts. What the test needs is
    distinct *actions*, so the class of the filename is used when the
    dataset exposes one.

    `clips_per_class` takes several clips of each action. The candidate set
    stays one caption per action, so the chance level does not move and the
    number of clusters — the clips, which are the unit of observation — grows.
    That is how a ten-clip measurement becomes a thirty-clip one without
    changing what the number means.
    """

    if clips_per_class <= 1:
        seen: set[str] = set()
        picked: list[int] = []
        for index, (path, caption) in enumerate(dataset.samples):
            key = _action_key(path, caption)
            if key in seen:
                continue
            seen.add(key)
            picked.append(index)
            if len(picked) == count:
                break
        return picked

    by_class: dict[str, list[int]] = {}
    for index, (path, caption) in enumerate(dataset.samples):
        by_class.setdefault(_action_key(path, caption), []).append(index)
    picked = []
    for key in sorted(by_class):
        picked.extend(by_class[key][:clips_per_class])
        if len(picked) >= count:
            break
    return picked[:count]


def caption_retrieval(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int = 20,
    timestep: int = 150,
    seed: int = 0,
    latent_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    normalize: bool = True,
    per_item: bool = False,
    clips_per_class: int = 1,
):
    """How often the model's own loss prefers the *right* caption.

    The paired gap compares two losses, and the difference between them is
    small next to the variance of a single loss, so a real dependence on the
    prompt hides inside the error bars. Retrieval asks a sharper question:
    given a noisy clip, which caption does the model prefer? If the model
    reads the prompt, the correct caption wins far more often than chance.

    Every clip is scored against every candidate caption on the *same* noisy
    latent and the *same* noise, so the comparison is paired. The result is
    the top-1 accuracy over the candidate set and the mean rank of the
    correct caption (1 is best).

    The latents are normalised with the training statistics unless
    `normalize` is turned off, because that is the distribution the U-Net
    was trained on.

    With `per_item=True` the result also carries the per-clip detail —
    the rank the correct caption took for each clip — which is what a
    repeated-trial analysis needs. A clip measured many times is one
    observation, not many, and the per-clip record is what lets the
    analysis cluster on it.
    """

    indices = pick_distinct(dataset, count, clips_per_class)
    if len(indices) < 2:
        raise ValueError("caption retrieval needs at least two clips")

    items = [dataset[i] for i in indices]
    captions = [dataset.samples[i][1] for i in indices]
    if clips_per_class > 1:
        # Several clips of one action share one candidate caption, so the
        # candidate set stays one caption per action and the chance level is
        # unchanged while the number of measured clips grows.
        class_captions: dict[str, str] = {}
        captions = []
        for index in indices:
            path, caption = dataset.samples[index]
            key = _action_key(path, caption)
            class_captions.setdefault(key, caption)
            captions.append(class_captions[key])
    candidates = list(dict.fromkeys(captions))

    if latent_stats is None and normalize:
        latent_stats = resolve_latent_stats(device)
    video = torch.stack([item["video"] for item in items])
    latents = encode_latents(vae, video, device, latent_stats, normalize)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(latents.shape, generator=generator).to(device)
    t = torch.full((len(items),), int(timestep), device=device, dtype=torch.long)
    noisy = diffusion.q_sample(latents, t, noise)

    losses = torch.zeros(len(items), len(candidates))
    with torch.no_grad():
        for column, candidate in enumerate(candidates):
            context = text_encoder.encode([candidate] * len(items)).to(device)
            prediction = unet(noisy, t, context)
            per_sample = ((prediction - noise) ** 2).flatten(start_dim=1).mean(dim=1)
            losses[:, column] = per_sample.cpu()

    correct_column = [candidates.index(caption) for caption in captions]
    correct_losses = losses[torch.arange(len(items)), correct_column]

    top1 = 0
    ranks = []
    for row in range(len(items)):
        order = torch.argsort(losses[row])
        rank = int((order == correct_column[row]).nonzero()[0].item()) + 1
        ranks.append(rank)
        if rank == 1:
            top1 += 1

    chance = 1.0 / len(candidates)
    result = {
        "clips": len(items),
        "candidates": len(candidates),
        "timestep": int(timestep),
        "top1": top1,
        "top1_accuracy": top1 / len(items),
        "chance": chance,
        "mean_rank": sum(ranks) / len(ranks),
        "mean_correct_loss": float(correct_losses.mean()),
        "captions": captions,
    }
    if per_item:
        result["items"] = [
            {
                "index": int(index),
                "caption": caption,
                "rank": int(rank),
                "correct": bool(rank == 1),
                "correct_loss": float(correct_losses[row]),
                "best_loss": float(losses[row].min()),
            }
            for row, (index, caption, rank) in enumerate(
                zip(indices, captions, ranks)
            )
        ]
    return result


def conditional_gap(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int,
    timesteps: tuple[int, ...] | None = None,
    latent_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    normalize: bool = True,
):
    """Compare correct-caption loss against mismatched and empty captions.

    The comparison is *paired*: for every clip the same noisy latent and the
    same noise are scored with the correct caption and with a mismatched
    one, and the per-clip differences are averaged. That removes the (large)
    variance of the individual losses, so a small but real dependence on the
    prompt stays measurable.

    At high noise levels the noisy latent already contains almost all the
    information, so the caption barely matters and the gap is diluted. The
    gap is therefore reported per noise level as well as overall.
    """

    indices = pick_distinct(dataset, count)
    items = [dataset[i] for i in indices]
    captions = [dataset.samples[i][1] for i in indices]

    if latent_stats is None and normalize:
        latent_stats = resolve_latent_stats(device)
    video = torch.stack([item["video"] for item in items])
    latents = encode_latents(vae, video, device, latent_stats, normalize)

    generator = torch.Generator(device="cpu").manual_seed(0)
    if timesteps is None:
        timesteps = (0, diffusion.timesteps // 4, diffusion.timesteps // 2)
    noise = torch.randn(latents.shape, generator=generator).to(device)

    correct_ctx = text_encoder.encode(captions)
    mismatched = captions[count // 2 :] + captions[: count // 2]
    mismatched_ctx = text_encoder.encode(mismatched)

    def per_sample(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ((prediction - target) ** 2).flatten(start_dim=1).mean(dim=1)

    results = {}
    for step in timesteps:
        t = torch.full((len(items),), int(step), device=device, dtype=torch.long)
        noisy = diffusion.q_sample(latents, t, noise)
        with torch.no_grad():
            pred_correct = unet(noisy, t, correct_ctx)
            pred_mismatched = unet(noisy, t, mismatched_ctx)
            pred_empty = unet(noisy, t, None)
            null_ctx = text_encoder.null_embedding.to(device)
            pred_null = unet(noisy, t, null_ctx.expand_as(correct_ctx))

        correct = per_sample(pred_correct, noise)
        mismatched_loss = per_sample(pred_mismatched, noise)
        differences = mismatched_loss - correct
        results[step] = {
            "correct": float(correct.mean()),
            "mismatched": float(mismatched_loss.mean()),
            "empty_prompt": float(per_sample(pred_null, noise).mean()),
            "no_context": float(per_sample(pred_empty, noise).mean()),
            "gap": float(differences.mean()),
            "gap_stderr": float(
                differences.std() / max(differences.numel(), 1) ** 0.5
            ),
            "wins": int((differences > 0).sum()),
        }

    combined = {key: 0.0 for key in results[next(iter(results))]}
    for values in results.values():
        for key in combined:
            combined[key] += values[key] / len(results)
    combined["clips"] = len(items)
    combined["captions"] = captions
    combined["by_timestep"] = {str(k): v for k, v in results.items()}
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a GENYX checkpoint")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--config", default=None)
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--unet", default=default_path("genyx/checkpoints/cpu_base/diffusion_last.pt"))
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=default_path("genyx/samples/evaluation"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = get_config(args.preset)
    if args.config:
        cfg = Config.load(args.config)

    device = torch.device("cpu" if args.device == "auto" else args.device)

    vae = build_vae_model(cfg, device).eval()
    unet = build_unet(cfg, device).eval()
    if Path(args.vae).exists():
        load_weights(vae, args.vae, device)
    if Path(args.unet).exists():
        step = load_weights(unet, args.unet, device)
        print(f"[genyx] evaluating diffusion checkpoint at step {step}")
    else:
        print(f"[genyx] WARNING: no checkpoint at {args.unet}")

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    dataset = VideoClipDataset(
        root=cfg.data.train_dir,
        resolution=cfg.data.resolution,
        frames=cfg.data.frames,
        frame_stride=cfg.data.frame_stride,
    )

    latent_stats = resolve_latent_stats(device)
    if latent_stats is None:
        print("[genyx] WARNING: no latent statistics found; latents stay unnormalised")

    scores = conditional_gap(
        unet,
        vae,
        text_encoder,
        diffusion,
        dataset,
        device,
        args.classes,
        latent_stats=latent_stats,
    )
    print("\n[genyx] noise-prediction MSE on real clips")
    for step, values in sorted(scores["by_timestep"].items(), key=lambda kv: int(kv[0])):
        print(
            f"  t={step:>4}  correct={values['correct']:.6f} "
            f"mismatched={values['mismatched']:.6f} "
            f"gap={values['gap']:+.6f} +/- {values['gap_stderr']:.6f} "
            f"(correct wins {values['wins']}/{scores['clips']})"
        )
        print(
            f"         empty prompt={values['empty_prompt']:.6f} "
            f"no context={values['no_context']:.6f}"
        )
    gap = scores["gap"]
    stderr = scores["gap_stderr"]
    print(f"  average text gap : {gap:+.6f} +/- {stderr:.6f}")
    if gap > 2 * stderr:
        print("  -> the model uses the prompt")
    elif gap < -2 * stderr:
        print("  -> the model prefers a mismatched prompt (suspicious)")
    else:
        print("  -> no measurable dependence on the prompt")
    print(f"  captions: {scores['captions']}\n")

    prompts = args.prompts or [
        "a person applying eye makeup",
        "a person playing basketball",
        "a person swimming",
        "a person doing push ups",
    ]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for prompt in prompts:
        context = text_encoder.encode_to_device([prompt], device)
        latents = sample_latents(
            unet,
            diffusion,
            context,
            (
                1,
                cfg.vae.latent_channels,
                max(cfg.data.frames // cfg.vae.temporal_downsample, 1),
                max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
                max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
            ),
            device,
            guidance=args.guidance,
            steps=args.steps,
            seed=args.seed,
            uncond_context=text_encoder.null_embedding.to(device),
        )
        with torch.no_grad():
            if latent_stats is not None:
                mean, std = latent_stats
                video = decode_latents(vae, latents, device, mean, std)
            else:
                video = decode_latents(vae, latents, device)
        frames = ((video[0] + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        frames = frames.permute(1, 2, 3, 0).cpu().numpy()

        safe = "".join(c if c.isalnum() else "_" for c in prompt.lower())[:40]
        grid = save_frame_grid(output_dir / f"{safe}_grid.png", frames)
        clip = write_video(output_dir / f"{safe}.mp4", frames, fps=cfg.data.frames)
        print(f"[genyx] {prompt!r} -> {clip} ({grid})")


if __name__ == "__main__":
    main()
