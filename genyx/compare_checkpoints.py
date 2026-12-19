"""Compare GENYX Core checkpoints on the same ground, fairly.

A checkpoint is only worth keeping if it beats the one it replaced, and the
comparison is only worth anything if both sides were produced the same way.
This script therefore holds everything fixed except the weights:

* the same prompts, in the same order;
* the same seeds, so the noise is the same noise;
* the same steps, guidance, resolution and frame count;
* the same VAE and the same text encoder, loaded once.

For every checkpoint it reports the same set of measurements — prompt
adherence (CLIP), temporal consistency, motion, visual quality — plus the
retrieval test, which asks whether the clip that was produced for one prompt
matches that prompt better than the others. The last one is the sharpest:
it settles in a few dozen clips whether the model reads the prompt at all.

An **untrained** variant is included by default: the same architecture with
random weights. It is the floor every trained checkpoint has to beat, and
without it "it got better" is a claim about nothing.

The output is a table (Markdown and JSON) plus a side-by-side video per
prompt, so the difference can be seen and not only read.

Usage:
    python3 -m genyx.compare_checkpoints \
        --checkpoints step9000=genyx/checkpoints/diffusion_009000.pt \
        --checkpoints step9615=genyx/checkpoints/diffusion_009615.pt \
        --checkpoints step60k=genyx/checkpoints/diffusion_last.pt \
        --vae genyx/checkpoints/vae_last.pt \
        --prompts "a person plays a guitar on a stage" \
        --seeds 0,1 \
        --output genyx/reports/core_checkpoints
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from .paths import default_path


def parse_pairs(values: list[str], flag: str) -> list[tuple[str, str]]:
    """The `--checkpoints name=path` arguments into pairs."""

    pairs = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag} must be written name=path, got {value!r}")
        name, path = value.split("=", 1)
        pairs.append((name.strip(), path.strip()))
    return pairs


def frames_to_uint8(frames) -> np.ndarray:
    """(T, C, H, W) in [-1, 1] to (T, H, W, 3) uint8."""

    array = frames.detach().float().cpu().numpy()
    array = (array + 1.0) / 2.0
    array = (array * 255.0).clip(0, 255).astype("uint8")
    return array.transpose(0, 2, 3, 1)


def side_by_side(clips: list[np.ndarray]) -> np.ndarray:
    """Put clips next to each other in one frame.

    The clips are resized to the smallest common height, so a checkpoint that
    produced a different resolution is still comparable.
    """

    usable = [clip for clip in clips if clip is not None and clip.shape[0] > 0]
    if not usable:
        raise ValueError("there are no clips to put side by side")
    height = min(clip.shape[1] for clip in usable)
    panels = []
    for clip in usable:
        resized = []
        for frame in clip:
            image = frame
            if image.shape[0] != height:
                scale = height / image.shape[0]
                width = max(1, int(round(image.shape[1] * scale)))
                image = _resize_nearest(image, (height, width))
            resized.append(image)
        panels.append(np.stack(resized))
    frames = min(panel.shape[0] for panel in panels)
    return np.concatenate([panel[:frames] for panel in panels], axis=2)


def _resize_nearest(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize an image to (height, width) without any library."""

    height, width = shape
    source_h, source_w = image.shape[:2]
    rows = (np.arange(height) * source_h // height).clip(0, source_h - 1)
    columns = (np.arange(width) * source_w // width).clip(0, source_w - 1)
    return image[rows][:, columns]


def markdown_table(rows: list[dict]) -> str:
    """The measurements as a Markdown table."""

    columns = [
        ("name", "checkpoint"),
        ("clip_alignment", "CLIP"),
        ("consistency", "consistency"),
        ("motion", "motion"),
        ("flicker", "flicker"),
        ("sharpness", "sharpness"),
        ("contrast", "contrast"),
        ("blank", "blank"),
        ("caption_accuracy", "caption acc"),
        ("caption_ci_low", "acc CI low"),
        ("caption_ci_high", "acc CI high"),
        ("caption_p_value", "acc p"),
        ("eps_mse_mean", "eps-MSE"),
        ("native_retrieval_top1", "noise retrieval"),
        ("native_retrieval_mean_rank", "noise rank"),
        ("seconds_per_clip", "s/clip"),
    ]

    def cell(value) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    lines = ["| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        lines.append(
            "| " + " | ".join(cell(row.get(key)) for key, _ in columns) + " |"
        )
    return "\n".join(lines)


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def run(
    checkpoints: list[tuple[str, str]],
    vae_path: str,
    prompts: list[str],
    seeds: list[int],
    output_dir: str | Path,
    preset: str = "cpu_base",
    steps: int = 8,
    guidance: float = 2.0,
    device: str = "auto",
    include_untrained: bool = True,
    save_videos: bool = True,
    fps: int = 8,
    native_metrics: bool = True,
    native_clips: int = 10,
    native_timesteps: tuple[int, ...] | None = None,
    denormalize: bool = True,
    data_root: str | None = None,
) -> dict:
    """Sample every variant on every prompt and seed, then score them.

    Two families of measurement are reported side by side.

    The **generated-video** metrics (CLIP alignment, consistency, motion,
    sharpness, retrieval over the sampled clips) describe what the model
    puts on the screen.

    The **native-pipeline** metrics (the noise-prediction error on real
    clips and the model's own caption retrieval) describe the model
    itself. They use the training pipeline — the same crop, resize and
    augmentation the training run used — and the same latent statistics,
    so they answer "is this checkpoint a good noise predictor?" rather
    than "did this particular sample turn out well?".
    """

    import torch

    from .config import get_config
    from .diffusion.schedule import GaussianDiffusion
    from .eval_session import EVAL_PROMPTS, sample_frames
    from .metrics import ClipAligner, temporal_consistency, visual_quality
    from .models.text_encoder import TextEncoder
    from .sample import build_unet, build_vae, checkpoint_config, load_weights
    from .train_utils import pick_device, seed_everything

    if not checkpoints and not include_untrained:
        raise ValueError("there is nothing to compare")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_config(preset)
    vae_cfg = checkpoint_config(vae_path)
    if vae_cfg is not None:
        cfg.vae = vae_cfg.vae

    device = pick_device(device if device != "auto" else cfg.train.device)
    seed_everything(0)

    vae = build_vae(cfg, device).eval()
    load_weights(vae, vae_path, device)

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    aligner = ClipAligner()
    text_embeddings = aligner.embed_texts(prompts)

    # The native pipeline: the same clips the training run saw, the same
    # latent statistics and the same normalisation.
    native_dataset = None
    native_stats = None
    if native_metrics:
        from .check_checkpoint import default_dataset, resolve_corpus_root
        from .evaluate import resolve_latent_stats

        try:
            # The corpus comes from the *checkpoint's* configuration, not from
            # the preset this script was started with. The preset points at
            # the whole extracted dataset, which includes the test split that
            # one of these checkpoints never saw, while the checkpoints point
            # at the training split. Measuring the two on different clips is
            # how the same checkpoint ends up with 0.44 here and 0.92 there.
            native_cfg = cfg
            if checkpoints and checkpoints[0][1]:
                native_cfg = checkpoint_config(checkpoints[0][1]) or cfg
            root = resolve_corpus_root(native_cfg, data_root)
            native_dataset = default_dataset(native_cfg, root=root)
            native_stats = resolve_latent_stats(device)
        except Exception as error:
            print(f"[genyx] native metrics unavailable: {error}", flush=True)
            native_dataset = None

    variants: list[tuple[str, str | None]] = [
        (name, path) for name, path in checkpoints
    ]
    if include_untrained:
        variants.append(("untrained", None))

    results: list[dict] = []
    clips_by_variant: dict[str, dict[int, np.ndarray]] = {}

    for name, path in variants:
        unet_cfg = checkpoint_config(path) if path else None
        variant_cfg = cfg
        if unet_cfg is not None:
            variant_cfg = unet_cfg
        unet = build_unet(variant_cfg, device).eval()
        if path is not None:
            load_weights(unet, path, device)

        alignments: list[float] = []
        consistencies: list[float] = []
        motions: list[float] = []
        flickers: list[float] = []
        sharpness: list[float] = []
        contrasts: list[float] = []
        blanks: list[float] = []
        timings: list[float] = []
        retrieval_hits = 0
        retrieval_total = 0
        retrieval_ranks: list[int] = []
        clips: dict[int, np.ndarray] = {}

        for index, prompt in enumerate(prompts):
            for seed in seeds:
                started = time.time()
                frames = sample_frames(
                    unet,
                    vae,
                    diffusion,
                    text_encoder,
                    device,
                    prompt,
                    variant_cfg,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed + index,
                    denormalize=denormalize,
                )
                timings.append(time.time() - started)
                if frames is None:
                    continue
                array = frames_to_uint8(frames)

                consistency = temporal_consistency(array)
                quality = visual_quality(array)
                consistencies.append(consistency["consistency"])
                motions.append(consistency["motion"])
                flickers.append(consistency["flicker"])
                sharpness.append(quality["sharpness"])
                contrasts.append(quality["contrast"])
                blanks.append(quality["blank"])

                alignment = aligner.score(array, prompt)
                if alignment is not None:
                    alignments.append(alignment)

                if text_embeddings is not None and seed == seeds[0]:
                    embedding = aligner.embed_images(array)
                    if embedding is not None:
                        scores = text_embeddings @ embedding
                        best = int(np.argmax(scores))
                        retrieval_total += 1
                        retrieval_hits += int(best == index)
                        retrieval_ranks.append(
                            int((scores > scores[index]).sum()) + 1
                        )

                if seed == seeds[0]:
                    clips[index] = array

        # The native-pipeline measurements: the noise-prediction error on
        # real clips and the model's own caption retrieval.
        native: dict = {}
        if native_dataset is not None:
            from .check_checkpoint import epsilon_mse
            from .evaluate import caption_retrieval

            try:
                health = epsilon_mse(
                    unet,
                    vae,
                    text_encoder,
                    diffusion,
                    native_dataset,
                    device,
                    count=native_clips,
                    timesteps=native_timesteps,
                    latent_stats=native_stats,
                )
                native["eps_mse_mean"] = health["mean_mse"]
                native["eps_mse_worst"] = health["worst_mse"]
                native["eps_mse_by_timestep"] = health["by_timestep"]
                native["healthy"] = health["healthy"]
            except Exception as error:
                print(f"[genyx] epsilon-MSE failed for {name}: {error}", flush=True)

            try:
                retrieval = caption_retrieval(
                    unet,
                    vae,
                    text_encoder,
                    diffusion,
                    native_dataset,
                    device,
                    count=native_clips,
                    timestep=max(diffusion.timesteps - 50, 1),
                    latent_stats=native_stats,
                )
                native["native_retrieval_top1"] = retrieval["top1_accuracy"]
                native["native_retrieval_mean_rank"] = retrieval["mean_rank"]
                native["native_retrieval_chance"] = retrieval["chance"]
            except Exception as error:
                print(f"[genyx] native retrieval failed for {name}: {error}", flush=True)

            # The caption-conditioning measurement with an interval that
            # accounts for the repeated trials. The trials on one clip are
            # not independent, so the unit of observation is the clip; the
            # interval comes from a bootstrap over clips.
            try:
                from .caption_eval import measure as caption_measure
                from .stats import summarise as clustered_summary

                measured = caption_measure(
                    unet,
                    vae,
                    text_encoder,
                    diffusion,
                    native_dataset,
                    device,
                    count=native_clips,
                    timesteps=native_timesteps or (50, 100, 150),
                    seeds=(0,),
                    latent_stats=native_stats,
                )
                summary = clustered_summary(
                    measured["per_clip"], measured["chance"], resamples=2000, seed=0
                )
                native["caption_accuracy"] = summary["accuracy"]
                native["caption_ci_low"] = summary["ci_low"]
                native["caption_ci_high"] = summary["ci_high"]
                native["caption_p_value"] = summary["p_value"]
                native["caption_significant"] = summary["significant"]
                native["caption_chance"] = summary["chance"]
                native["caption_clusters"] = summary["clusters"]
            except Exception as error:
                print(f"[genyx] clustered caption retrieval failed for {name}: {error}", flush=True)

        clips_by_variant[name] = clips
        row = {
            "name": name,
            "path": path,
            "clip_alignment": _mean(alignments),
            "consistency": _mean(consistencies),
            "motion": _mean(motions),
            "flicker": _mean(flickers),
            "sharpness": _mean(sharpness),
            "contrast": _mean(contrasts),
            "blank": _mean(blanks),
            "retrieval_top1": (
                retrieval_hits / retrieval_total if retrieval_total else None
            ),
            "retrieval_mean_rank": _mean([float(r) for r in retrieval_ranks]),
            "retrieval_chance": 1.0 / len(prompts) if prompts else None,
            "seconds_per_clip": _mean(timings),
            "clips": len(timings),
            "prompts": len(prompts),
            "seeds": len(seeds),
            "steps": steps,
            "guidance": guidance,
        }
        row.update(native)
        results.append(row)
        print(f"[genyx] {name}: {results[-1]}", flush=True)

        del unet
        if device.type == "cuda":
            torch.cuda.empty_cache()

    videos: list[str] = []
    if save_videos:
        from .media import write_video

        for index, prompt in enumerate(prompts):
            panels = []
            for name, _ in variants:
                clip = clips_by_variant.get(name, {}).get(index)
                if clip is not None:
                    panels.append(clip)
            if len(panels) < 2:
                continue
            path = output_dir / f"prompt{index:02d}_side_by_side.mp4"
            write_video(path, side_by_side(panels), fps=fps)
            videos.append(str(path))
            for (name, _), clip in zip(variants, panels):
                single = output_dir / f"prompt{index:02d}_{name}.mp4"
                write_video(single, clip, fps=fps)

    report = {
        "prompts": prompts,
        "seeds": seeds,
        "steps": steps,
        "guidance": guidance,
        "device": str(device),
        "checkpoints": results,
        "videos": videos,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    table = markdown_table(results)
    (output_dir / "report.md").write_text(
        "# GENYX Core — checkpoint comparison\n\n"
        + table
        + "\n\n**Caption acc** is the share of real clips whose own caption the "
        "model prefers over the other captions, measured in latent space. The "
        "interval is a bootstrap over the *clips*, because the repeated "
        "trials on one clip are not independent observations; **acc p** is "
        "the randomisation test on the clip-level accuracies. This is the "
        "number that says whether the model reads its prompt.\n"
        "\n**eps-MSE** is the noise-prediction error on real clips, measured "
        "through the training pipeline. The trivial predictor — predicting "
        "zero noise — scores 1.0, so anything below that beats doing "
        "nothing.\n"
        "\n**Noise retrieval** is the same retrieval measured at a single "
        "timestep, kept because it was the earlier report's headline number.\n"
    )
    print(table, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare GENYX Core checkpoints on identical prompts and seeds"
    )
    parser.add_argument(
        "--checkpoints",
        action="append",
        default=[],
        metavar="name=path",
        help="a checkpoint to compare; repeat for several",
    )
    parser.add_argument("--vae", default=default_path("genyx/checkpoints/vae_last.pt"))
    parser.add_argument("--preset", default="cpu_base")
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument(
        "--prompt-set",
        choices=("core", "full"),
        default="core",
        help="'core' is the eight fixed evaluation prompts; 'full' is a wider "
        "deterministic spread taken from the wording table",
    )
    parser.add_argument("--prompt-count", type=int, default=32)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=default_path("genyx/reports/core_checkpoints"))
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--no-untrained",
        action="store_true",
        help="skip the random-weight baseline",
    )
    parser.add_argument(
        "--no-videos", action="store_true", help="skip writing the videos"
    )
    parser.add_argument(
        "--no-native-metrics",
        action="store_true",
        help="skip the noise-prediction and native-retrieval measurements",
    )
    parser.add_argument(
        "--native-clips",
        type=int,
        default=10,
        help="real clips used for the native-pipeline measurements",
    )
    parser.add_argument(
        "--native-timesteps",
        default=None,
        help="timesteps for the noise-prediction error, e.g. 10,50,100,150",
    )
    parser.add_argument(
        "--no-denormalize",
        action="store_true",
        help="decode the latents without putting them back into the VAE's "
        "space; this reproduces the pipeline as it was before the fix, so "
        "the two can be compared on identical prompts and seeds",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="the directory of clips the native-pipeline measurements are "
        "taken on; the default is the corpus the checkpoints were trained on",
    )
    args = parser.parse_args()

    from .eval_session import EVAL_PROMPTS, build_eval_prompts

    if args.prompts:
        prompts = list(args.prompts)
    elif args.prompt_set == "full":
        prompts = list(build_eval_prompts(args.prompt_count))
    else:
        prompts = list(EVAL_PROMPTS)
    seeds = [int(value) for value in str(args.seeds).split(",") if value.strip()]

    native_timesteps = None
    if args.native_timesteps:
        native_timesteps = tuple(
            int(value) for value in args.native_timesteps.split(",")
        )

    run(
        checkpoints=parse_pairs(args.checkpoints, "--checkpoints"),
        vae_path=args.vae,
        prompts=prompts,
        seeds=seeds,
        output_dir=args.output,
        preset=args.preset,
        steps=args.steps,
        guidance=args.guidance,
        device=args.device,
        include_untrained=not args.no_untrained,
        save_videos=not args.no_videos,
        fps=args.fps,
        native_metrics=not args.no_native_metrics,
        native_clips=args.native_clips,
        native_timesteps=native_timesteps,
        denormalize=not args.no_denormalize,
        data_root=args.data,
    )


if __name__ == "__main__":
    main()
