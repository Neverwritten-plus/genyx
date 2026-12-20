"""Train the GENYX latent video diffusion model (stage 2).

The model denoises VAE latents of a video clip conditioned on a CLIP text
embedding. Text embeddings are randomly dropped during training so that
classifier-free guidance is available at sampling time.

Usage:
    python3 -m genyx.train_diffusion --preset cpu_tiny
    python3 -m genyx.train_diffusion --preset gpu_base --device cuda
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .caption_binding import binding_accuracy, caption_binding_loss
from .temporal import CLIP_RANGE as TEMPORAL_CLIP_RANGE
from .temporal import temporal_consistency_loss
from .models.latent_stats import (
    DEFAULT_STATS_PATH as LATENT_STATS_PATH,
    fit_latent_stats,
    load_latent_stats,
    normalize_latents,
)
from .config import get_config
from .data import latent_cache
from .data.dataset import SyntheticVideoDataset, VideoClipDataset
from .diffusion.schedule import GaussianDiffusion
from .models.text_encoder import TextEncoder
from .models.unet3d import UNet3D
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
from .training_reliability import CheckpointStore, LossGuard, rng_state
from .training_monitor import BestCheckpoint, EarlyStopper
from .eval_session import evaluate, score_of
from .metrics import ClipAligner

#: The clean-sample estimate is only used where the signal survives the
#: noise. Below this much signal the estimate is mostly noise divided by a
#: small number, and the temporal term would be charging the model for the
#: structure of noise.
TEMPORAL_MIN_SIGNAL = 0.1


def _read_monitor_state(path: Path) -> dict | None:
    """The early-stopping counters from a previous run, if there are any."""

    import json

    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data.get("stopper")


def write_preview(
    unet,
    vae,
    diffusion,
    text_encoder,
    device,
    ckpt_dir,
    step,
    cfg,
    latent_stats=None,
):
    """Decode a short sample and save a contact sheet of its frames."""

    from .media import save_frame_grid
    from .sample import decode_latents
    prompt = "a person moving"
    was_training = unet.training
    unet.eval()

    try:
        context = text_encoder.encode_to_device([prompt], device)
        shape = (
            1,
            vae.latent_channels,
            max(cfg.data.frames // cfg.vae.temporal_downsample, 1),
            max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
            max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
        )
        latents = diffusion.ddim_sample(
            unet,
            shape,
            device,
            context=context,
            guidance_scale=2.0,
            steps=8,
            uncond_context=text_encoder.null_embedding.to(device),
        )
        # The sampler works in normalised latent space; the decoder expects
        # the VAE's own space.
        if latent_stats is None:
            from .evaluate import resolve_latent_stats

            latent_stats = resolve_latent_stats(device)
        if latent_stats is not None:
            mean, std = latent_stats
            video = decode_latents(vae, latents, device, mean, std)
        else:
            video = decode_latents(vae, latents, device)
        frames = ((video[0] + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        frames = frames.permute(1, 2, 3, 0).cpu().numpy()
        return save_frame_grid(Path(ckpt_dir) / "samples" / f"preview_{step:06d}.png", frames)
    except Exception as error:  # a preview must never kill a training run
        print(f"[genyx] preview failed: {error}", flush=True)
        return None
    finally:
        unet.train(was_training)


def measure_retrieval(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int = 10,
    latent_stats=None,
):
    """How often the model's own loss prefers the clip's real caption.

    This is the metric that says whether the prompt is being read. The
    paired text gap says the same thing but with far less power: the
    difference between two losses is small next to the variance of either
    one, so it needs thousands of clips to become significant. Retrieval
    asks a sharper question and settles it with ten.
    """

    from .evaluate import caption_retrieval

    try:
        return caption_retrieval(
            unet,
            vae,
            text_encoder,
            diffusion,
            dataset,
            device,
            count=count,
            latent_stats=latent_stats,
        )
    except Exception as error:  # a metric must never kill a training run
        print(f"[genyx] retrieval measurement failed: {error}", flush=True)
        return None


def measure_text_gap(
    unet,
    vae,
    text_encoder,
    diffusion,
    dataset,
    device,
    count: int = 6,
    latent_stats=None,
):
    """Compare the noise-prediction loss for correct vs mismatched captions."""

    from .evaluate import conditional_gap

    try:
        return conditional_gap(
            unet,
            vae,
            text_encoder,
            diffusion,
            dataset,
            device,
            count,
            latent_stats=latent_stats,
        )
    except Exception as error:  # a metric must never kill a training run
        print(f"[genyx] text gap measurement failed: {error}", flush=True)
        return None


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


def group_key(path) -> str:
    """The source-video group a clip belongs to.

    UCF101 names its clips `v_Class_gNN_cMM.avi`. The `gNN` part is the group:
    the four to seven videos of one group are cut from the same long video, so
    they share a background, a viewpoint and often the same actors. A split
    that puts one of them in the training set and another in the validation
    set measures how well the model recognises a *shooting setup*, not how well
    it generalises to new footage.

    The key therefore carries the class as well as the group number, because
    the same group number is reused across classes.
    """

    from .data.captions import action_name

    stem = Path(path).stem
    match = re.search(r"_g(\d+)", stem)
    group = match.group(1) if match else stem
    return f"{action_name(Path(path))}/g{group}"


def holdout_split(dataset, fraction: float, seed: int = 0):
    """Split a clip dataset into a training half and a held-out half.

    The split is made **by source-video group**, not by clip and not even by
    video. The clips of one video are near-duplicates of each other, and the
    videos of one group are cut from the same long video, so both are near
    duplicates of each other in a stronger sense. A split that cuts inside a
    group lets the model meet validation footage it has already memorised, and
    the metrics then measure memorisation instead of generalisation.

    The seed is fixed, so the same groups are held out on every run and two
    runs can be compared against each other.
    """

    import copy
    import random

    videos = sorted({path for path, _ in dataset.samples})
    if not videos or fraction <= 0:
        return dataset, None

    # Group the videos, then shuffle the groups rather than the videos: every
    # video of a group lands on the same side of the split.
    groups: dict[str, list[Path]] = {}
    for path in videos:
        groups.setdefault(group_key(path), []).append(path)
    if len(groups) < 2:
        return dataset, None

    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    cut = max(1, int(round(len(order) * fraction)))
    held_groups = set(order[:cut])

    held = {path for key in held_groups for path in groups[key]}
    if not held:
        return dataset, None

    validation = copy.copy(dataset)
    validation.samples = [
        (path, caption) for path, caption in dataset.samples if path in held
    ]
    if not validation.samples:
        return dataset, None

    training = copy.copy(dataset)
    training.samples = [
        (path, caption) for path, caption in dataset.samples if path not in held
    ]
    return training, validation


def build_models(cfg, device):
    vae = VideoVAE(
        in_channels=cfg.vae.in_channels,
        latent_channels=cfg.vae.latent_channels,
        base_channels=cfg.vae.base_channels,
        channel_multipliers=cfg.vae.channel_multipliers,
        num_res_blocks=cfg.vae.num_res_blocks,
        spatial_downsample=cfg.vae.spatial_downsample,
        temporal_downsample=cfg.vae.temporal_downsample,
        groups=cfg.vae.groups,
    ).to(device)
    vae.eval()
    vae.requires_grad_(False)

    unet = UNet3D(
        in_channels=cfg.vae.latent_channels,
        out_channels=cfg.vae.latent_channels,
        model_channels=cfg.unet.model_channels,
        channel_multipliers=cfg.unet.channel_multipliers,
        num_res_blocks=cfg.unet.num_res_blocks,
        attention_levels=cfg.unet.attention_levels,
        num_heads=cfg.unet.num_heads,
        num_layers=cfg.unet.num_layers,
        context_dim=cfg.unet.context_dim or 512,
        dropout=cfg.unet.dropout,
        groups=cfg.unet.groups,
        text_init_std=getattr(cfg.unet, "text_init_std", 0.02),
    ).to(device)

    return vae, unet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="cpu_tiny")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", default=None)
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
    parser.add_argument("--vae", default=None, help="path to a trained VAE checkpoint")
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--text-lr-multiplier",
        type=float,
        default=None,
        help="learning-rate multiplier for the text pathway",
    )
    parser.add_argument(
        "--text-drop-rate",
        type=float,
        default=None,
        help="fraction of clips trained unconditionally (classifier-free guidance)",
    )
    parser.add_argument(
        "--fit-text-stats",
        action="store_true",
        help="recompute the CLIP text standardisation statistics",
    )
    parser.add_argument(
        "--fit-latent-stats",
        action="store_true",
        help="recompute the VAE latent mean and standard deviation",
    )
    parser.add_argument(
        "--caption-binding-weight",
        type=float,
        default=None,
        help="weight of the caption-ranking loss that makes the prompt matter",
    )
    parser.add_argument(
        "--caption-binding-margin",
        type=float,
        default=None,
        help="how far the correct caption must beat a wrong one",
    )
    parser.add_argument(
        "--caption-binding-every",
        type=int,
        default=None,
        help="apply the caption-ranking loss every N steps",
    )
    parser.add_argument(
        "--temporal-weight",
        type=float,
        default=None,
        help="weight of the temporal-consistency loss that removes the "
        "flicker without removing the motion",
    )
    parser.add_argument(
        "--temporal-mode",
        choices=("structure", "smooth", "excess"),
        default=None,
        help="'structure' reproduces the clip's real frame-to-frame "
        "differences; 'smooth' asks the prediction not to curve along time; "
        "'excess' charges only the movement the prediction adds",
    )
    parser.add_argument(
        "--temporal-every",
        type=int,
        default=None,
        help="apply the temporal-consistency loss every N steps",
    )
    parser.add_argument(
        "--cache-latents",
        dest="cache_latents",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="encode the corpus once and train on cached latents (default: on)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="run the held-out evaluation every N steps",
    )
    parser.add_argument(
        "--best-metric",
        default=None,
        help="the held-out measurement the best checkpoint is chosen by",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="stop after this many evaluations without an improvement",
    )
    parser.add_argument(
        "--no-auto-resume",
        dest="auto_resume",
        action="store_false",
        default=None,
        help="do not resume from the newest checkpoint in the output directory",
    )
    args = parser.parse_args()

    cfg = get_config(args.preset)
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
    if args.output:
        cfg.train.checkpoint_dir = args.output
    if args.text_lr_multiplier is not None:
        cfg.train.text_lr_multiplier = args.text_lr_multiplier
    if args.text_drop_rate is not None:
        cfg.diffusion.text_drop_rate = args.text_drop_rate
    if args.caption_binding_weight is not None:
        cfg.train.caption_binding_weight = args.caption_binding_weight
    if args.caption_binding_margin is not None:
        cfg.train.caption_binding_margin = args.caption_binding_margin
    if args.caption_binding_every is not None:
        cfg.train.caption_binding_every = args.caption_binding_every
    if args.temporal_weight is not None:
        cfg.train.temporal_weight = args.temporal_weight
    if args.temporal_mode is not None:
        cfg.train.temporal_mode = args.temporal_mode
    if args.temporal_every is not None:
        cfg.train.temporal_every = args.temporal_every
    if args.cache_latents is not None:
        cfg.data.cache_latents = args.cache_latents
    if args.eval_every is not None:
        cfg.train.eval_every = args.eval_every
    if args.best_metric is not None:
        cfg.train.best_metric = args.best_metric
    if args.early_stop_patience is not None:
        cfg.train.early_stop_patience = args.early_stop_patience
    if args.auto_resume is not None:
        cfg.train.auto_resume = args.auto_resume

    seed_everything(cfg.train.seed)
    device = pick_device(args.device if args.device != "auto" else cfg.train.device)
    print(f"[genyx] training diffusion on {device}")

    dataset = build_dataset(cfg, args.synthetic)
    print(f"[genyx] {len(dataset)} clips")

    # The metrics are measured on videos the model has never seen. A metric
    # taken on the training videos says how well the corpus was memorised,
    # which is a different question and an easier one.
    validation = None
    if not args.synthetic and cfg.data.val_fraction > 0:
        dataset, validation = holdout_split(
            dataset, cfg.data.val_fraction, seed=cfg.train.seed
        )
        print(
            f"[genyx] holding out {len(validation)} clips from "
            f"{len({p for p, _ in validation.samples})} videos for validation"
        )
    eval_dataset = validation if validation is not None else dataset

    # The captions are collected *after* the split, so the text statistics
    # are fitted on the training half alone. Fitting them on the whole
    # corpus would let the held-out captions influence the whitening, and
    # the validation numbers would then no longer be held out.
    captions = list(dict.fromkeys(str(c) for c in dataset.captions))
    print(f"[genyx] {len(captions)} unique training captions")

    vae, unet = build_models(cfg, device)
    if args.vae and Path(args.vae).exists():
        load_checkpoint(args.vae, vae, None, None, device)
        print(f"[genyx] loaded VAE from {args.vae}")
    else:
        print("[genyx] WARNING: no VAE checkpoint, latents come from an untrained VAE")

    # The diffusion process assumes unit-scale, zero-mean data. The VAE's
    # latents are neither, so they are normalised before the model sees
    # them and the sampler inverts the same transform before decoding.
    if args.fit_latent_stats or not LATENT_STATS_PATH.exists():
        fit_latent_stats(vae, dataset, device)
        print(f"[genyx] wrote latent statistics to {LATENT_STATS_PATH}")
    latent_mean, latent_std = load_latent_stats(device=device)
    print(
        "[genyx] latent statistics: mean "
        + ", ".join(f"{float(v):+.2f}" for v in latent_mean)
        + " std "
        + ", ".join(f"{float(v):.2f}" for v in latent_std)
    )

    # The diffusion stage never trains the VAE, so the corpus is encoded once
    # and the training loop reads latents instead of pixels. The cache is keyed
    # on the encoder and the clip shape, so a retrained VAE or a new resolution
    # rebuilds it rather than training on stale latents.
    train_data = dataset
    if cfg.data.cache_latents and not args.synthetic:
        cache_path = latent_cache.cache_path_for(cfg)
        meta = latent_cache.cache_meta(
            cfg, vae_path=args.vae or "", latent_stats_path=LATENT_STATS_PATH
        )
        cached = latent_cache.load_latent_cache(cache_path, meta)
        if cached is None:
            print(f"[genyx] building latent cache at {cache_path}")
            cached = latent_cache.build_latent_cache(
                vae,
                dataset,
                device,
                cache_path,
                meta,
                latent_mean,
                latent_std,
                batch_size=max(cfg.train.batch_size, 4),
                num_workers=min(cfg.data.num_workers, 2),
            )
        else:
            print(f"[genyx] reusing latent cache at {cache_path}")
        train_data = cached

    loader = DataLoader(
        train_data,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers if train_data is dataset else 0,
        drop_last=True,
    )

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir,
        model_name=cfg.text_encoder,
        device=device,
    )
    # The text embeddings are whitened against the training captions.
    # Without this the model only ever sees the constant "this is an English
    # sentence" component of every CLIP embedding and learns to condition on
    # that instead of on what the prompt actually says.
    from .models.text_encoder import DEFAULT_STATS_PATH

    if args.fit_text_stats or not DEFAULT_STATS_PATH.exists():
        text_encoder.fit_stats(captions, alpha=cfg.text_alpha)
        print(f"[genyx] wrote text statistics to {DEFAULT_STATS_PATH}")
    else:
        print(f"[genyx] using text statistics from {DEFAULT_STATS_PATH}")
    print(f"[genyx] text context dim: {text_encoder.context_dim}")

    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)

    # The text pathway gets a larger learning rate: the unconditional
    # solution is much easier to fit, so without this the model settles on it
    # and never learns to read the prompt.
    text_parameters, other_parameters = [], []
    for name, parameter in unet.named_parameters():
        if (
            name.startswith("text_proj")
            or name.startswith("text_in")
            or ".attn2." in name
        ):
            text_parameters.append(parameter)
        else:
            other_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_parameters, "lr": cfg.train.lr, "lr_scale": 1.0},
            {
                "params": text_parameters,
                "lr": cfg.train.lr * cfg.train.text_lr_multiplier,
                "lr_scale": cfg.train.text_lr_multiplier,
            },
        ],
        weight_decay=cfg.train.weight_decay,
    )
    ema = EMA(unet, cfg.train.ema_decay)
    scaler = make_scaler(device, cfg.train.mixed_precision)
    if cfg.train.mixed_precision:
        print(f"[genyx] mixed precision: {scaler.is_enabled()}")

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    log_path = ckpt_dir / "diffusion_train.jsonl"
    store = CheckpointStore(ckpt_dir, prefix="diffusion")
    loss_guard = LossGuard()

    # The best checkpoint and the early-stopping counters survive a restart:
    # an interrupted session that starts over would otherwise forget which
    # checkpoint was the good one.
    stopper_state_path = ckpt_dir / "early_stop_state.json"
    best_state_path = ckpt_dir / "best_state.json"
    stopper = EarlyStopper(
        patience=cfg.train.early_stop_patience,
        min_delta=cfg.train.early_stop_min_delta,
        mode="max",
    )
    best = BestCheckpoint(path=ckpt_dir / "diffusion_best.pt", mode="max")
    best.restore_state(best_state_path)
    stopper.restore(_read_monitor_state(stopper_state_path))
    if best.score is not None:
        print(
            f"[genyx] continuing from a previous run: best "
            f"{cfg.train.best_metric}={best.score:.4f} at step {best.step}"
        )

    start_step = 0
    resume_path = Path(args.resume) if args.resume else None
    if resume_path is None and cfg.train.auto_resume and store.latest_path.exists():
        # An interrupted session leaves a checkpoint behind. Picking it up
        # is what makes a long run survive a restart.
        resume_path = store.latest_path
        print(f"[genyx] auto-resuming from {resume_path}")
    if resume_path is not None and resume_path.exists():
        # The store verifies the digest before it loads, so a checkpoint that
        # was truncated on the way to disk is refused rather than resumed.
        start_step, restored = store.load(
            unet, resume_path, ema=ema, optimizer=optimizer, map_location=device
        )
        print(f"[genyx] resumed from step {start_step}")
        if restored:
            print("[genyx] the random stream was restored with the checkpoint")

    step = start_step
    timer = Timer()
    running: dict[str, float] = {}
    # The CLIP aligner is created once and reused: it loads a model, and
    # the evaluation runs many times per training run.
    aligner = ClipAligner()
    binding_sum = 0.0
    binding_count = 0
    binding_acc_sum = 0.0
    binding_acc_count = 0
    temporal_sum = 0.0
    temporal_count = 0
    accum = max(1, cfg.train.grad_accum)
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
                group["lr"] = lr * group.get("lr_scale", 1.0)

            # The cached path hands over pre-encoded, normalised latents; the
            # uncached one encodes the clip here. Either way the model below
            # only ever sees latents.
            if "latent" in batch:
                latents = batch["latent"].to(device).float()
            else:
                video = batch["video"].to(device)
                with torch.no_grad(), autocast(device, cfg.train.mixed_precision):
                    latents = vae.encode(video)
                    latents = normalize_latents(latents.float(), latent_mean, latent_std)
            batch_size = latents.shape[0]

            captions_batch = [str(c) for c in batch["caption"]]
            context = text_encoder.encode_to_device(captions_batch, device)

            # Classifier-free guidance: replace some text embeddings with the
            # embedding of the empty prompt, so the model learns an
            # unconditional branch it can be guided against.
            # Kept before the dropout: the binding term needs to know which
            # caption belongs to which clip, and a dropped clip has no caption
            # of its own any more.
            binding_context = context

            if cfg.diffusion.text_drop_rate > 0:
                drop = (
                    torch.rand(context.shape[0], device=device)
                    < cfg.diffusion.text_drop_rate
                )
                null_context = text_encoder.null_embedding.to(device)
                context = torch.where(
                    drop[:, None, None], null_context.expand_as(context), context
                )

            t = torch.randint(0, cfg.diffusion.timesteps, (batch_size,), device=device)
            noise = torch.randn_like(latents)
            x_t = diffusion.q_sample(latents, t, noise)

            with autocast(device, cfg.train.mixed_precision):
                model_out = unet(x_t, t, context)
                loss = torch.nn.functional.mse_loss(model_out, noise) / accum

                # The caption-ranking term. It asks the model to prefer the
                # caption that belongs to the clip over one that does not,
                # on the very same noisy latent, which is the question the
                # retrieval measurement asks at evaluation time.
                binding_value = 0.0
                apply_binding = (
                    cfg.train.caption_binding_weight > 0
                    and cfg.train.caption_binding_every > 0
                    and step % cfg.train.caption_binding_every == 0
                )
                if apply_binding:
                    binding = caption_binding_loss(
                        unet,
                        x_t,
                        t,
                        binding_context,
                        noise,
                        margin=cfg.train.caption_binding_margin,
                    )
                    loss = loss + (
                        cfg.train.caption_binding_weight * binding / accum
                    )
                    binding_value = float(binding.detach())

                # The temporal-consistency term. It works on the *predicted
                # clean sample*, which the step already has: the noise
                # prediction is turned back into x0 and compared with the
                # real clip's frame-to-frame structure. The flicker in a
                # sampled clip is the model's own, so the fix belongs here
                # rather than in the sampler, where it can only be hidden by
                # flattening the motion.
                temporal_value = 0.0
                apply_temporal = (
                    cfg.train.temporal_weight > 0
                    and cfg.train.temporal_every > 0
                    and step % cfg.train.temporal_every == 0
                )
                if apply_temporal:
                    predicted_x0 = diffusion.predict_x0_from_eps(
                        x_t, t, model_out
                    ).clamp(-TEMPORAL_CLIP_RANGE, TEMPORAL_CLIP_RANGE)
                    per_sample = temporal_consistency_loss(
                        predicted_x0,
                        latents,
                        mode=cfg.train.temporal_mode,
                        reduction="none",
                    )
                    # The clean-sample estimate only holds together when
                    # there is signal in it. At a high timestep it is mostly
                    # the noise divided by a small number, and charging the
                    # model for the structure of noise teaches it nothing.
                    reliable = diffusion.alphas_cumprod[t] > TEMPORAL_MIN_SIGNAL
                    if bool(reliable.any()):
                        temporal = per_sample[reliable].mean()
                        loss = loss + (
                            cfg.train.temporal_weight * temporal / accum
                        )
                        temporal_value = float(temporal.detach())

                # The noise-prediction error on its own. The total loss also
                # carries the caption-ranking term, so logging the total
                # under the name "mse" hides the quantity people actually
                # want to watch. Both are reported separately.
                mse_value = float(model_out.detach().sub(noise).pow(2).mean())

            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                if cfg.train.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            ema.update(unet)

            step += 1
            loss_value = float(loss.detach()) * accum

            # A loss that is not a number poisons the weights, the EMA and
            # every checkpoint after it. Stop here, with the last good
            # checkpoint intact, rather than training on noise for an hour.
            ok, why = loss_guard.check(loss_value)
            if not ok:
                loss_guard.note_step(step)
                print(f"[genyx] stopping at step {step}: {why}", flush=True)
                print(
                    f"[genyx] the last good loss was {loss_guard.last_good}",
                    flush=True,
                )
                done = True
                break

            running["loss"] = running.get("loss", 0.0) + loss_value
            running["mse"] = running.get("mse", 0.0) + mse_value
            running["steps"] = running.get("steps", 0.0) + 1

            if binding_value:
                binding_sum += binding_value
                binding_count += 1

            if temporal_value:
                temporal_sum += temporal_value
                temporal_count += 1

            # The accuracy is the training-time version of the retrieval
            # measurement: the share of clips whose own caption explains the
            # noise better than another clip's caption.
            if cfg.train.caption_binding_weight > 0 and step % cfg.train.log_every == 0:
                binding_acc = binding_accuracy(
                    unet, x_t, t, binding_context, noise
                )
                binding_acc_sum += binding_acc
                binding_acc_count += 1

            if step % cfg.train.log_every == 0:
                # The window can be shorter than `log_every` when a run is
                # resumed, so the divisor is the number of steps that were
                # actually accumulated. Dividing by `log_every` made the
                # first window after every resume look like a jump in loss.
                counted = int(running.pop("steps", 0)) or 1
                avg = {k: v / counted for k, v in running.items()}
                running = {}
                elapsed = timer.elapsed
                extra = ""
                if binding_count:
                    extra = (
                        f" binding={binding_sum / binding_count:.4f}"
                        f" ({binding_count} applied)"
                    )
                if binding_acc_count:
                    extra += (
                        f" binding_acc={binding_acc_sum / binding_acc_count:.2f}"
                    )
                if temporal_count:
                    extra += (
                        f" temporal={temporal_sum / temporal_count:.4f}"
                        f" ({temporal_count} applied)"
                    )
                print(
                    f"[genyx] step {step}/{cfg.train.max_steps} "
                    f"{format_metrics(avg)} lr={lr:.2e} "
                    f"{elapsed:.0f}s ({step/max(elapsed,1e-6):.2f} it/s){extra}",
                    flush=True,
                )
                write_jsonl(log_path, {"step": step, **avg, "lr": lr, "elapsed": elapsed})

            if step % cfg.train.save_every == 0:
                # No score is passed here on purpose: the store's own "best"
                # slot is driven by whatever number it is given, and the
                # checkpoint that matters is the one with the best
                # *held-out* score, which the evaluation chooses.
                store.save(
                    unet,
                    step=step,
                    ema=ema,
                    optimizer=optimizer,
                    config=cfg.to_dict(),
                    rng=rng_state(),
                )
                print(f"[genyx] saved checkpoint at step {step}", flush=True)

            if cfg.train.sample_every and step % cfg.train.sample_every == 0:
                preview = write_preview(
                    unet,
                    vae,
                    diffusion,
                    text_encoder,
                    device,
                    ckpt_dir,
                    step,
                    cfg,
                    latent_stats=(latent_mean, latent_std),
                )
                if preview is not None:
                    print(f"[genyx] preview saved to {preview}", flush=True)

            # The held-out evaluation. It runs on its own interval because
            # it samples video, which costs more than a training step.
            if cfg.train.eval_every and step % cfg.train.eval_every == 0:
                results = evaluate(
                    unet,
                    vae,
                    diffusion,
                    text_encoder,
                    device,
                    cfg,
                    eval_dataset=eval_dataset,
                    aligner=aligner,
                    latent_stats=(latent_mean, latent_std),
                )
                score = score_of(results, cfg.train.best_metric)
                write_jsonl(log_path, {"step": step, **results, "best_metric": cfg.train.best_metric})

                printable = {
                    key: value
                    for key, value in results.items()
                    if isinstance(value, (int, float))
                }
                print(
                    f"[genyx] eval at step {step}: "
                    + " ".join(f"{k}={v:.4f}" for k, v in printable.items()),
                    flush=True,
                )

                # The checkpoint is written before the score is judged, so
                # the copy that wins is the one that was measured.
                checkpoint = store.save(
                    unet,
                    step=step,
                    ema=ema,
                    optimizer=optimizer,
                    config=cfg.to_dict(),
                    rng=rng_state(),
                )

                if score is not None:
                    improved = stopper.update(score, step)
                    if improved:
                        if best.update(checkpoint, score, step):
                            best.save_state(best_state_path)
                            print(
                                f"[genyx] new best {cfg.train.best_metric}={score:.4f} "
                                f"at step {step} -> {best.path}",
                                flush=True,
                            )
                    if stopper.should_stop:
                        print(
                            f"[genyx] stopping early at step {step}: no improvement "
                            f"in {cfg.train.best_metric} for {stopper.since_improvement} "
                            f"evaluations (best {stopper.best:.4f} at step "
                            f"{stopper.best_step})",
                            flush=True,
                        )
                        done = True
                        break
                    stopper.save_state(stopper_state_path)

    store.save(
        unet,
        step=step,
        ema=ema,
        optimizer=optimizer,
        config=cfg.to_dict(),
        rng=rng_state(),
    )
    best.save_state(best_state_path)
    print(f"[genyx] done in {timer.elapsed:.0f}s -> {store.latest_path}")
    if best.score is not None:
        print(
            f"[genyx] best {cfg.train.best_metric}={best.score:.4f} at step "
            f"{best.step} -> {best.path}"
        )


if __name__ == "__main__":
    main()
