"""Configuration objects for GENYX.

Two presets ship with the project:

  cpu_tiny  — sized to train on a couple of CPU cores (this sandbox).
  gpu_base  — the shape you actually want when a GPU is available.

Everything downstream reads a `Config`, so switching presets never requires
code changes: only the numbers change.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VAEConfig:
    """Spatial-temporal autoencoder that compresses clips to a latent grid."""

    in_channels: int = 3
    latent_channels: int = 4
    base_channels: int = 32
    channel_multipliers: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    # Spatial downsample factor per multiplier level: 1, 2, 4 => 8x total.
    spatial_downsample: int = 8
    # Temporal downsample factor: 2x total.
    temporal_downsample: int = 2
    groups: int = 32

    @property
    def downsample_factor(self) -> int:
        return self.spatial_downsample * self.temporal_downsample


@dataclass
class UNetConfig:
    """Latent video diffusion backbone."""

    in_channels: int = 4
    out_channels: int = 4
    model_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    attention_levels: tuple[int, ...] = (1, 2)
    num_heads: int = 4
    num_layers: int = 2
    context_dim: int = 512
    dropout: float = 0.0
    groups: int = 32
    text_init_std: float = 0.02


@dataclass
class DiffusionConfig:
    """Noise schedule and objective."""

    timesteps: int = 1000
    schedule: str = "cosine"
    prediction_type: str = "epsilon"
    # Fraction of samples whose text is dropped, enabling classifier-free
    # guidance at sampling time.
    text_drop_rate: float = 0.1


@dataclass
class DataConfig:
    """Clip sampling parameters."""

    resolution: int = 64
    frames: int = 8
    frame_stride: int = 2
    train_dir: str = "genyx/data/extracted/UCF101_subset"
    cache_dir: str = "genyx/data/cache"
    max_clips_per_video: int = 4
    num_workers: int = 2
    samples_per_epoch: int = 2000
    #: Encode the corpus with the frozen VAE once and train on the cached
    #: latents, instead of re-encoding every clip on every step. Roughly a
    #: third of a CPU step is spent in the encoder; the cache removes it.
    cache_latents: bool = True
    #: The share of the corpus held out for validation. The split is made by
    #: video, so the clips of one video never straddle it. Zero turns the
    #: holdout off and measures the metrics on the training videos.
    val_fraction: float = 0.05


@dataclass
class TrainConfig:
    """Optimisation settings."""

    stage: str = "diffusion"
    batch_size: int = 2
    epochs: int = 1
    max_steps: int = 4000
    lr: float = 1e-4
    warmup_steps: int = 100
    # The text pathway gets a larger learning rate. Without it the model
    # settles on the much easier unconditional solution and ignores the
    # prompt entirely.
    text_lr_multiplier: float = 10.0
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    log_every: int = 25
    save_every: int = 500
    sample_every: int = 1000
    #: How many held-out clips the retrieval metric uses. Ten clips give a
    #: coarse answer (one clip is ten points of accuracy); thirty-two gives
    #: a number worth watching, and the evaluation runs on videos the model
    #: has never seen.
    eval_count: int = 32
    num_workers: int = 2
    seed: int = 0
    device: str = "cpu"
    mixed_precision: bool = False
    grad_accum: int = 1
    checkpoint_dir: str = "genyx/checkpoints"
    resume: str | None = None
    # Cap on training samples per video per epoch, keeps CPU runs tractable.
    max_seconds: float = 1e9
    #: The perceptual loss the decoder is trained with: none | grad | vgg.
    #: `grad` is free and runs anywhere; `vgg` is the strongest and needs
    #: torchvision and a GPU to be worth it.
    perceptual_kind: str = "none"
    #: How much weight the perceptual loss carries against the pixel loss.
    perceptual_weight: float = 0.0
    #: How much the caption-ranking loss carries against the diffusion loss.
    #: Zero turns it off. The term costs a second forward and backward
    #: pass, so it is applied to a fraction of the steps.
    caption_binding_weight: float = 0.0
    #: The margin the correct caption must beat the wrong one by.
    caption_binding_margin: float = 0.0
    #: Apply the caption-ranking loss on one step in this many.
    caption_binding_every: int = 4
    #: How much weight the temporal-consistency term carries against the
    #: diffusion loss. Zero turns it off. The term costs no extra forward
    #: pass — it is computed from the prediction the step already made — so
    #: it can be applied to every step.
    temporal_weight: float = 0.0
    #: Which temporal term to use: ``structure`` asks the prediction to
    #: reproduce the real clip's frame-to-frame differences, ``smooth`` asks
    #: it not to curve along time, and ``excess`` charges only the movement
    #: the prediction *adds*. See :mod:`genyx.temporal`.
    temporal_mode: str = "structure"
    #: Apply the temporal term on one step in this many.
    temporal_every: int = 1
    #: How often the held-out evaluation runs. Zero disables it, which is
    #: what the short CPU presets do: the evaluation samples video and
    #: costs more than a training step.
    eval_every: int = 0
    #: The held-out measurement the best checkpoint is chosen by. The
    #: options are the ones the evaluation produces: retrieval_top1
    #: (generalisation), clip_alignment (prompt adherence), consistency
    #: (temporal consistency) or text_gap.
    best_metric: str = "retrieval_top1"
    #: Stop after this many evaluations without an improvement. Zero turns
    #: the early stop off and lets the run use its whole step budget.
    early_stop_patience: int = 0
    #: The smallest change that counts as an improvement.
    early_stop_min_delta: float = 0.0
    #: Resume from the newest checkpoint in the output directory when the
    #: run starts, so an interrupted session continues instead of starting
    #: over.
    auto_resume: bool = True


def _remap_paths(raw: dict[str, Any]) -> None:
    """Point the paths in a stored configuration at the directories that exist.

    A configuration written before the rename carries paths such as
    ``genyx/data/extracted/UCF101_subset/train``.  The directory has moved,
    so those paths are remapped here, once, where the configuration is
    read.  The configuration itself is not rewritten on disk.
    """

    from .paths import remap_config_path

    data = raw.get("data")
    if isinstance(data, dict):
        for key in ("train_dir", "cache_dir"):
            if key in data:
                data[key] = remap_config_path(data[key])

    train = raw.get("train")
    if isinstance(train, dict):
        for key in ("checkpoint_dir", "resume"):
            if key in train:
                train[key] = remap_config_path(train[key])

    if "text_encoder_dir" in raw:
        raw["text_encoder_dir"] = remap_config_path(raw["text_encoder_dir"])


@dataclass
class Config:
    """Top-level configuration."""
    name: str = "genyx_cpu_tiny"
    vae: VAEConfig = field(default_factory=VAEConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    text_encoder: str = "openai/clip-vit-base-patch32"
    text_encoder_dir: str = "genyx/models/clip-vit-base-patch32"
    # Strength of the whitening applied to the CLIP text embeddings.
    # 0 keeps the raw CLIP scale, 1 is full whitening, 0.5 is a good balance.
    text_alpha: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        def build(klass, data):
            fields = {f.name for f in dataclasses.fields(klass)}
            return klass(**{k: v for k, v in data.items() if k in fields})

        raw = dict(raw)
        raw["vae"] = build(VAEConfig, raw.get("vae", {}))
        raw["unet"] = build(UNetConfig, raw.get("unet", {}))
        raw["diffusion"] = build(DiffusionConfig, raw.get("diffusion", {}))
        raw["data"] = build(DataConfig, raw.get("data", {}))
        raw["train"] = build(TrainConfig, raw.get("train", {}))
        _remap_paths(raw)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def cpu_tiny() -> Config:
    """Smallest configuration that still trains end-to-end on CPU."""

    return Config(
        name="genyx_cpu_tiny",
        vae=VAEConfig(
            latent_channels=4,
            base_channels=24,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=1,
            spatial_downsample=4,
            temporal_downsample=2,
            groups=8,
        ),
        unet=UNetConfig(
            model_channels=48,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=1,
            attention_levels=(1,),
            num_heads=4,
            num_layers=2,
            context_dim=512,
            groups=8,
        ),
        diffusion=DiffusionConfig(timesteps=200),
        data=DataConfig(
            resolution=64,
            frames=8,
            frame_stride=4,
            max_clips_per_video=4,
            samples_per_epoch=300,
            num_workers=2,
        ),
        train=TrainConfig(
            stage="diffusion",
            batch_size=2,
            max_steps=600,
            lr=2e-4,
            warmup_steps=20,
            log_every=10,
            save_every=200,
            sample_every=300,
            num_workers=2,
            device="cpu",
        ),
    )


def cpu_base() -> Config:
    """The configuration used for the real training runs on this machine.

    Trains on the full UCF-101 corpus (13k clips) instead of the 400-video
    sample. The wider U-Net and the stronger text conditioning are what make
    the model actually respond to a prompt rather than memorising the corpus.
    """

    return Config(
        name="genyx_cpu_base",
        vae=VAEConfig(
            latent_channels=4,
            base_channels=24,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=1,
            spatial_downsample=4,
            temporal_downsample=2,
            groups=8,
        ),
        unet=UNetConfig(
            model_channels=64,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=1,
            attention_levels=(0, 1),
            num_heads=4,
            num_layers=2,
            context_dim=512,
            dropout=0.1,
            groups=8,
        ),
        diffusion=DiffusionConfig(timesteps=200, text_drop_rate=0.2),
        data=DataConfig(
            resolution=64,
            frames=8,
            frame_stride=4,
            max_clips_per_video=4,
            train_dir="genyx/data/extracted/UCF-101",
            samples_per_epoch=20000,
            num_workers=2,
        ),
        train=TrainConfig(
            stage="diffusion",
            batch_size=4,
            max_steps=4000,
            lr=2e-4,
            warmup_steps=50,
            log_every=25,
            save_every=500,
            sample_every=500,
            eval_every=500,
            best_metric="retrieval_top1",
            early_stop_patience=4,
            num_workers=2,
            device="cpu",
            perceptual_kind="grad",
            perceptual_weight=1.0,
        ),
    )


def gpu_base() -> Config:
    """The configuration to use once a GPU is available."""

    return Config(
        name="genyx_gpu_base",
        vae=VAEConfig(
            latent_channels=4,
            base_channels=96,
            channel_multipliers=(1, 2, 3, 4),
            num_res_blocks=2,
            spatial_downsample=8,
            temporal_downsample=2,
            groups=32,
        ),
        unet=UNetConfig(
            model_channels=320,
            channel_multipliers=(1, 2, 4, 4),
            num_res_blocks=2,
            attention_levels=(1, 2, 3),
            num_heads=8,
            num_layers=2,
            context_dim=768,
            groups=32,
        ),
        diffusion=DiffusionConfig(timesteps=1000),
        data=DataConfig(
            resolution=256,
            frames=16,
            frame_stride=4,
            samples_per_epoch=100000,
            num_workers=8,
        ),
        train=TrainConfig(
            stage="diffusion",
            batch_size=2,
            max_steps=200000,
            lr=1e-4,
            warmup_steps=1000,
            log_every=50,
            save_every=1000,
            sample_every=2000,
            num_workers=8,
            device="cuda",
            mixed_precision=True,
            perceptual_kind="vgg",
            perceptual_weight=1.0,
        ),
    )


def gpu_colab() -> Config:
    """A configuration that fits a free Colab/Kaggle T4 (16 GB).

    The `gpu_base` preset assumes a modern datacenter GPU: 256x256 frames,
    a 320-channel U-Net and a 1000-step schedule. A free T4 is far smaller,
    so this preset trades resolution and width for speed: 128x128, 16 frames,
    a 128-channel U-Net and the same 512-dimensional CLIP text context the
    rest of the pipeline uses.
    """

    return Config(
        name="genyx_gpu_colab",
        vae=VAEConfig(
            latent_channels=4,
            base_channels=64,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=2,
            spatial_downsample=4,
            temporal_downsample=2,
            groups=16,
        ),
        unet=UNetConfig(
            model_channels=128,
            channel_multipliers=(1, 2, 2),
            num_res_blocks=2,
            attention_levels=(0, 1),
            num_heads=8,
            num_layers=2,
            context_dim=512,
            dropout=0.1,
            groups=16,
        ),
        diffusion=DiffusionConfig(timesteps=200, text_drop_rate=0.3),
        data=DataConfig(
            resolution=128,
            frames=16,
            frame_stride=4,
            train_dir="genyx/data/extracted/UCF-101",
            samples_per_epoch=100000,
            num_workers=8,
        ),
        train=TrainConfig(
            stage="diffusion",
            batch_size=4,
            max_steps=100000,
            lr=2e-4,
            warmup_steps=500,
            log_every=50,
            save_every=1000,
            sample_every=2000,
            num_workers=8,
            device="cuda",
            mixed_precision=True,
            text_lr_multiplier=40,
            perceptual_kind="vgg",
            perceptual_weight=1.0,
        ),
    )


def cpu_hires() -> Config:
    """The `cpu_base` architecture, trained at twice the resolution.

    The architecture is identical to `cpu_base` — same channels, same
    down-sampling, same attention levels — so the 64x64 checkpoints load into
    it unchanged. Only the *data* resolution differs, which is the point: the
    question this preset answers is whether a model that was trained at 64x64
    can be trained at 128x128, not whether a bigger model is needed.

    Everything convolutional in the pipeline is resolution-agnostic, so the
    VAE encodes 128x128 into an 8x8 latent grid and the U-Net works on it.
    """

    config = cpu_base()
    config.name = "genyx_cpu_hires"
    config.data = dataclasses.replace(config.data, resolution=128)
    config.train = dataclasses.replace(config.train, batch_size=2, max_steps=100000)
    return config


PRESETS = {
    "cpu_tiny": cpu_tiny,
    "cpu_base": cpu_base,
    "cpu_hires": cpu_hires,
    "gpu_base": gpu_base,
    "gpu_colab": gpu_colab,
}


def get_config(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name]()
