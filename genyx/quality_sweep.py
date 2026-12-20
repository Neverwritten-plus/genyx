"""Generation quality: native resolution and temporal flickering.

Two questions are answered here, both with the same discipline as the
caption evaluation: every number is measured on the same prompts with the
same seeds, the interval comes from a bootstrap over the independent unit
(the prompt), and the comparison against the floor is made rather than
assumed.

**Higher native resolution.** The model was trained at 64x64. The network is
convolutional, so it *can* be run at a larger latent grid, but nothing about
the training says the result will be good. This module samples the same
prompts at several resolutions and reports, for each: CLIP alignment (does
the picture still match the words), temporal consistency and flicker (is it
still a moving picture), sharpness and contrast (is there any detail at all),
and the VAE's own reconstruction ceiling at that resolution. The ceiling
matters: if the decoder cannot hold a 128x128 frame together, the diffusion
model is being asked for something the codec cannot deliver, and no amount
of sampling fixes it.

**Temporal flickering.** The flicker number is the standard deviation of the
difference between neighbouring frames. Three sources are separated:

* the *footage* — how much the real clips move, which sets the scale;
* the *decoder* — the VAE round trip of real footage, which shows whether
  the codec itself flickers;
* the *sampler* — what the diffusion model adds on top of that.

A mitigation is only worth reporting if it is measured, so three are tried
and each one is scored with the same metrics: more sampling steps, a lower
guidance scale, and a temporal smoothing of the latents before decoding.

Usage:
    python3 -m genyx.quality_sweep \
        --unet genyx/checkpoints/diffusion_last.pt \
        --resolutions 64,96,128 --steps 8,16 --guidance 2.0 \
        --prompts 4 --output genyx/reports/quality_sweep/resolution.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .config import get_config
from .eval_session import build_eval_prompts, sample_frames
from .evaluate import resolve_latent_stats
from .metrics import ClipAligner, temporal_consistency, visual_quality
from .paths import resolve_path
from .sample import decode_latents
from .stats import cluster_bootstrap


def to_uint8(frames: torch.Tensor) -> np.ndarray:
    """(T, 3, H, W) in [-1, 1] -> (T, H, W, 3) uint8."""

    array = frames.detach().float().cpu().numpy()
    array = (array + 1.0) / 2.0
    array = (array * 255.0).clip(0, 255).astype("uint8")
    return array.transpose(0, 2, 3, 1)


def frame_metrics(frames: np.ndarray) -> dict[str, float]:
    """The metrics of one clip, in the same form the evaluator reports them."""

    temporal = temporal_consistency(frames)
    quality = visual_quality(frames)
    return {
        "flicker": float(temporal["flicker"]),
        "motion": float(temporal["motion"]),
        "consistency": float(temporal["consistency"]),
        "sharpness": float(quality["sharpness"]),
        "contrast": float(quality["contrast"]),
        "blank": float(quality["blank"]),
    }


def smooth_latents(latents: torch.Tensor, weight: float) -> torch.Tensor:
    """Blend each latent frame with its temporal neighbours.

    A little temporal smoothing of the latent sequence removes the
    high-frequency noise that the sampler leaves between frames, which is
    what the eye reads as flicker. The frames are still the model's own; only
    the frame-to-frame noise is damped.
    """

    if weight <= 0.0:
        return latents
    blended = latents.clone()
    middle = latents[:, :, 1:-1]
    neighbours = (latents[:, :, :-2] + latents[:, :, 2:]) / 2.0
    blended[:, :, 1:-1] = (1.0 - weight) * middle + weight * neighbours
    return blended


def measure_clip(
    unet,
    vae,
    diffusion,
    text_encoder,
    device,
    cfg,
    prompt: str,
    steps: int,
    guidance: float,
    seed: int,
    latent_stats,
    smooth: float = 0.0,
) -> tuple[dict[str, float], np.ndarray]:
    """Sample one clip and measure it.

    The smoothing has to happen on the latents, before the decoder, so the
    sample is taken once and decoded twice when the smoothing is on.
    """

    from .sample import sample_latents

    torch.manual_seed(seed)
    context = text_encoder.encode_to_device([prompt], device)
    shape = (
        1,
        cfg.vae.latent_channels,
        max(cfg.data.frames // cfg.vae.temporal_downsample, 1),
        max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
        max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
    )
    latents = sample_latents(
        unet,
        diffusion,
        context,
        shape,
        device,
        guidance=guidance,
        steps=steps,
        seed=seed,
        uncond_context=text_encoder.null_embedding.to(device),
    )
    mean, std = latent_stats if latent_stats is not None else (None, None)
    video = decode_latents(vae, latents, device, mean, std)
    frames = to_uint8(video[0].permute(1, 0, 2, 3))

    if smooth > 0.0:
        smoothed = smooth_latents(latents, smooth)
        video = decode_latents(vae, smoothed, device, mean, std)
        frames = to_uint8(video[0].permute(1, 0, 2, 3))

    return frame_metrics(frames), frames


def real_clip_metrics(root: str | Path, resolution: int, frames: int, count: int) -> dict[str, float]:
    """The flicker of the real footage, which is the scale for everything else."""

    from .data.dataset import VideoClipDataset

    dataset = VideoClipDataset(root, resolution=resolution, frames=frames, deterministic=True)
    results = []
    for index in range(min(count, len(dataset))):
        item = dataset[index]
        array = item["video"].permute(1, 2, 3, 0).numpy()
        array = ((array + 1.0) / 2.0 * 255.0).clip(0, 255).astype("uint8")
        results.append(frame_metrics(array))
    return {key: float(sum(r[key] for r in results) / max(len(results), 1)) for key in results[0]}


def reconstruction_metrics(
    vae,
    device,
    root: str | Path,
    resolution: int,
    frames: int,
    count: int,
) -> dict[str, float]:
    """The VAE's own ceiling at this resolution.

    Real footage goes through the encoder and the decoder and the result is
    measured. Whatever flicker survives this round trip is the decoder's
    doing, and no sampling setting can remove it.
    """

    from .data.dataset import VideoClipDataset

    dataset = VideoClipDataset(root, resolution=resolution, frames=frames, deterministic=True)
    results = []
    for index in range(min(count, len(dataset))):
        clip = dataset[index]["video"].unsqueeze(0).to(device)
        with torch.no_grad():
            latents = vae.encode(clip)
            # The round trip stays in the VAE's own latent space, so no
            # denormalisation applies; the shared helper is used anyway so
            # there is exactly one place that touches the decoder.
            video = decode_latents(vae, latents.float(), device)
        array = to_uint8(video[0].permute(1, 0, 2, 3))
        results.append(frame_metrics(array))
    if not results:
        return {}
    return {
        key: float(sum(r[key] for r in results) / len(results)) for key in results[0]
    }


def summarise(values: list[float]) -> dict[str, float]:
    """A bootstrap interval over the prompts, which are the independent unit."""

    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "prompts": 0}
    clusters = [[value] for value in values]
    interval = cluster_bootstrap(clusters, resamples=4000, seed=0)
    return {
        "mean": interval["estimate"],
        "low": interval["low"],
        "high": interval["high"],
        "prompts": interval["clusters"],
    }


def run(
    unet_path: str | None,
    vae_path: str,
    preset: str,
    resolutions: tuple[int, ...],
    steps: tuple[int, ...],
    guidance: tuple[float, ...],
    prompts: int,
    device: str,
    data_root: str | Path,
    smooth_weights: tuple[float, ...] = (0.0,),
) -> dict[str, object]:
    """The sweep itself."""

    from .caption_eval import load_models

    cfg, vae, unet, text_encoder, diffusion, resolved = load_models(
        unet_path, vae_path, preset, device
    )
    stats = resolve_latent_stats(resolved)
    aligner = ClipAligner()
    prompt_list = build_eval_prompts(prompts) if prompts else ()

    report: dict[str, object] = {
        "unet": unet_path or "untrained",
        "data": str(data_root),
        "prompts": list(prompt_list),
        "steps": list(steps),
        "guidance": list(guidance),
        "resolutions": {},
    }

    for resolution in resolutions:
        local = dataclasses.replace(cfg)
        local.data = dataclasses.replace(cfg.data, resolution=resolution)
        entry: dict[str, object] = {
            "latent_grid": [
                local.vae.latent_channels,
                max(local.data.frames // local.vae.temporal_downsample, 1),
                max(resolution // local.vae.spatial_downsample, 1),
            ],
            "real": real_clip_metrics(data_root, resolution, local.data.frames, prompts),
            "reconstruction": reconstruction_metrics(
                vae, resolved, data_root, resolution, local.data.frames, prompts
            ),
            "settings": {},
        }

        for step_count in steps:
            for scale in guidance:
                for weight in smooth_weights:
                    key = f"steps{step_count}_guidance{scale}_smooth{weight}"
                    flickers: list[float] = []
                    consistencies: list[float] = []
                    motions: list[float] = []
                    sharpness: list[float] = []
                    contrasts: list[float] = []
                    alignments: list[float] = []
                    for index, prompt in enumerate(prompt_list):
                        clip_metrics, clip_frames = measure_clip(
                            unet,
                            vae,
                            diffusion,
                            text_encoder,
                            resolved,
                            local,
                            prompt,
                            step_count,
                            scale,
                            2000 + index,
                            stats,
                            smooth=weight,
                        )
                        flickers.append(clip_metrics["flicker"])
                        consistencies.append(clip_metrics["consistency"])
                        motions.append(clip_metrics["motion"])
                        sharpness.append(clip_metrics["sharpness"])
                        contrasts.append(clip_metrics["contrast"])
                        alignment = aligner.score(clip_frames, prompt)
                        if alignment is not None:
                            alignments.append(alignment)
                    entry["settings"][key] = {
                        "steps": step_count,
                        "guidance": scale,
                        "smooth": weight,
                        "flicker": summarise(flickers),
                        "consistency": summarise(consistencies),
                        "motion": summarise(motions),
                        "sharpness": summarise(sharpness),
                        "contrast": summarise(contrasts),
                        "clip_alignment": summarise(alignments),
                    }

        report["resolutions"][str(resolution)] = entry

    return report


def run_mitigations(
    unet_path: str | None,
    vae_path: str,
    preset: str,
    steps: int,
    guidance: float,
    prompts: int,
    device: str,
    data_root: str | Path,
    smooth_weights: tuple[float, ...] = (0.0, 0.25, 0.5),
) -> dict[str, object]:
    """One mitigation at a time, so each effect can be attributed.

    The three mitigations are applied one at a time and the *same* prompts and
    seeds are used for all of them, so the comparison is paired:

    * more sampling steps — fewer steps leave more noise in the latents;
    * a lower guidance scale — a high scale pushes every frame further from
      the unconditional prediction, and the frames drift apart;
    * temporal smoothing of the latents — the flicker is removed by damping
      the frame-to-frame noise rather than by asking the model for something
      else.

    A mitigation is only worth its cost if it removes flicker **without**
    removing the motion, so motion and prompt alignment are reported beside
    the flicker.
    """

    from .caption_eval import load_models

    cfg, vae, unet, text_encoder, diffusion, resolved = load_models(
        unet_path, vae_path, preset, device
    )
    stats = resolve_latent_stats(resolved)
    aligner = ClipAligner()
    prompt_list = build_eval_prompts(prompts) if prompts else ()

    baseline_flickers: list[float] = []
    baseline_motions: list[float] = []
    baseline_alignments: list[float] = []
    for index, prompt in enumerate(prompt_list):
        clip_metrics, clip_frames = measure_clip(
            unet, vae, diffusion, text_encoder, resolved, cfg, prompt,
            steps, guidance, 2000 + index, stats, smooth=0.0,
        )
        baseline_flickers.append(clip_metrics["flicker"])
        baseline_motions.append(clip_metrics["motion"])
        alignment = aligner.score(clip_frames, prompt)
        if alignment is not None:
            baseline_alignments.append(alignment)

    variants: dict[str, object] = {
        "baseline": {
            "steps": steps,
            "guidance": guidance,
            "smooth": 0.0,
            "flicker": summarise(baseline_flickers),
            "motion": summarise(baseline_motions),
            "clip_alignment": summarise(baseline_alignments),
        }
    }

    for weight in smooth_weights:
        if weight <= 0.0:
            continue
        flickers: list[float] = []
        motions: list[float] = []
        alignments: list[float] = []
        for index, prompt in enumerate(prompt_list):
            clip_metrics, clip_frames = measure_clip(
                unet, vae, diffusion, text_encoder, resolved, cfg, prompt,
                steps, guidance, 2000 + index, stats, smooth=weight,
            )
            flickers.append(clip_metrics["flicker"])
            motions.append(clip_metrics["motion"])
            alignment = aligner.score(clip_frames, prompt)
            if alignment is not None:
                alignments.append(alignment)
        variants[f"smooth{weight}"] = {
            "steps": steps,
            "guidance": guidance,
            "smooth": weight,
            "flicker": summarise(flickers),
            "motion": summarise(motions),
            "clip_alignment": summarise(alignments),
            "paired_flicker_difference": summarise(
                [a - b for a, b in zip(flickers, baseline_flickers)]
            ),
            "paired_motion_difference": summarise(
                [a - b for a, b in zip(motions, baseline_motions)]
            ),
        }

    # The other two mitigations: more sampling steps and a lower guidance
    # scale. Each is measured against the same baseline, on the same prompts
    # with the same seeds, so the difference is the mitigation's own effect.
    for label, alt_steps, alt_guidance, alt_smooth in (
        ("steps32", 32, guidance, 0.0),
        ("guidance1.0", steps, 1.0, 0.0),
        ("guidance1.0_smooth0.5", steps, 1.0, 0.5),
    ):
        if alt_steps == steps and alt_guidance == guidance and alt_smooth == 0.0:
            continue
        flickers = []
        motions = []
        alignments = []
        for index, prompt in enumerate(prompt_list):
            clip_metrics, clip_frames = measure_clip(
                unet, vae, diffusion, text_encoder, resolved, cfg, prompt,
                alt_steps, alt_guidance, 2000 + index, stats, smooth=alt_smooth,
            )
            flickers.append(clip_metrics["flicker"])
            motions.append(clip_metrics["motion"])
            alignment = aligner.score(clip_frames, prompt)
            if alignment is not None:
                alignments.append(alignment)
        variants[label] = {
            "steps": alt_steps,
            "guidance": alt_guidance,
            "smooth": alt_smooth,
            "flicker": summarise(flickers),
            "motion": summarise(motions),
            "clip_alignment": summarise(alignments),
            "paired_flicker_difference": summarise(
                [a - b for a, b in zip(flickers, baseline_flickers)]
            ),
            "paired_motion_difference": summarise(
                [a - b for a, b in zip(motions, baseline_motions)]
            ),
        }

    return {
        "unet": unet_path or "untrained",
        "data": str(data_root),
        "prompts": list(prompt_list),
        "steps": steps,
        "guidance": guidance,
        "real": real_clip_metrics(data_root, cfg.data.resolution, cfg.data.frames, prompts),
        "reconstruction": reconstruction_metrics(
            vae, resolved, data_root, cfg.data.resolution, cfg.data.frames, prompts
        ),
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure generation quality across native resolutions "
        "and sampling settings"
    )
    parser.add_argument("--unet", default="genyx/checkpoints/diffusion_last.pt")
    parser.add_argument("--vae", default="genyx/checkpoints/vae_last.pt")
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--resolutions", default="64")
    parser.add_argument("--steps", default="8")
    parser.add_argument("--guidance", default="2.0")
    parser.add_argument("--smooth", default="0.0")
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--data",
        default="genyx/data/extracted/UCF101_subset/test",
        help="the footage the real-clip and reconstruction numbers come from",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--mitigations",
        action="store_true",
        help="measure the flicker mitigations one at a time instead of the "
        "full grid, so each effect can be attributed",
    )
    args = parser.parse_args()

    unet_path = None if args.unet == "untrained" else args.unet
    # The corpus lives inside the repository, so a repository-relative path
    # is resolved the same way the checkpoint paths are.
    data_root = str(resolve_path(args.data))

    if args.mitigations:
        report = run_mitigations(
            unet_path=unet_path,
            vae_path=args.vae,
            preset=args.preset,
            steps=int(args.steps.split(",")[0]),
            guidance=float(args.guidance.split(",")[0]),
            prompts=args.prompts,
            device=args.device,
            data_root=data_root,
            smooth_weights=tuple(
                float(value) for value in args.smooth.split(",") if value.strip()
            ),
        )
    else:
        report = run(
            unet_path=unet_path,
            vae_path=args.vae,
            preset=args.preset,
            resolutions=tuple(
                int(value) for value in args.resolutions.split(",") if value.strip()
            ),
            steps=tuple(int(value) for value in args.steps.split(",") if value.strip()),
            guidance=tuple(
                float(value) for value in args.guidance.split(",") if value.strip()
            ),
            smooth_weights=tuple(
                float(value) for value in args.smooth.split(",") if value.strip()
            ),
            prompts=args.prompts,
            device=args.device,
            data_root=data_root,
        )

    print(json.dumps(report, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
