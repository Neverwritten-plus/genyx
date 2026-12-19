"""Configuration for GENYX Vision: which foundation, how to run it, how to tune it.

The defaults target a free 16 GB GPU (Google Colab T4, Kaggle T4/P100) with
bf16 weights, CPU offload and, where it helps, int8 quantisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .registry import DEFAULT_MODEL, get_facts


@dataclass
class LoraConfig:
    """Parameter-efficient fine-tuning settings."""

    enabled: bool = True
    rank: int = 32
    alpha: int = 32
    dropout: float = 0.0
    #: Attention and feed-forward projections the adapter is attached to.
    #: The names follow the diffusers module naming, which is shared by the
    #: Wan, CogVideoX and LTX transformers.
    target_modules: tuple[str, ...] = (
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "ffn.net.0.proj",
        "ffn.net.2",
    )


@dataclass
class TrainConfig:
    """Fine-tuning loop settings."""

    max_steps: int = 2000
    batch_size: int = 1
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    height: int = 480
    width: int = 832
    num_frames: int = 49
    fps: int = 16
    gradient_checkpointing: bool = True
    adam_8bit: bool = True
    max_train_seconds: float = 0.0
    seed: int = 0
    logging_every: int = 10
    save_every: int = 250
    #: Where the adapter, optimiser state and step counter are written.
    output_dir: str = "genyx_vision/checkpoints/lora"
    #: Optional second copy on persistent storage (Google Drive on Colab).
    mirror_dir: str = ""


@dataclass
class VisionConfig:
    """Everything needed to load and run one foundation model."""

    model: str = DEFAULT_MODEL
    task: str = "t2v"
    #: "auto" lets the hardware decide: FP16 on a Turing T4, BF16 on Ampere
    #: and newer, FP32 on the CPU. See `genyx_vision/precision.py`.
    dtype: str = "auto"
    #: none | model | sequential | group
    offload: str = "model"
    vae_tiling: bool = True
    #: none | int8 | nf4
    quantization: str = "none"
    num_inference_steps: int = 30
    guidance_scale: float = 5.0
    height: int = 480
    width: int = 832
    num_frames: int = 49
    fps: int = 16
    seed: int = 0
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    #: Optional local snapshot directory; empty means "download from the Hub".
    local_dir: str = ""

    @property
    def facts(self):
        return get_facts(self.model)

    @property
    def repo_id(self) -> str:
        return self.facts.repo_id

    def with_model(self, model: str, **overrides) -> "VisionConfig":
        """Return a copy that uses another registered foundation."""

        config = replace(self, model=model, **overrides)
        return config


PRESETS: dict[str, VisionConfig] = {
    # The default engine: text-to-video, Apache-2.0, 8.19 GB inference VRAM.
    "wan-1.3b-t2v": VisionConfig(
        model="wan-1.3b-t2v",
        task="t2v",
        dtype="auto",
        offload="model",
        quantization="none",
        num_inference_steps=30,
        guidance_scale=5.0,
        height=480,
        width=832,
        num_frames=49,
        fps=16,
        lora=LoraConfig(rank=32, alpha=32),
        train=TrainConfig(
            max_steps=2000,
            batch_size=1,
            learning_rate=1e-4,
            height=480,
            width=832,
            num_frames=49,
            fps=16,
        ),
    ),
    # The low-memory smoke configuration: one prompt, 416x240, 17 frames and
    # 20 steps. It is the first thing to run on a new machine, because it
    # proves the whole path (weights, precision, offload, decode, write) in a
    # couple of minutes without risking an out-of-memory crash.
    "wan-1.3b-smoke": VisionConfig(
        model="wan-1.3b-t2v",
        task="t2v",
        dtype="auto",
        offload="model",
        quantization="none",
        num_inference_steps=20,
        guidance_scale=5.0,
        height=240,
        width=416,
        num_frames=17,
        fps=12,
        lora=LoraConfig(rank=16, alpha=16),
        train=TrainConfig(
            max_steps=50,
            batch_size=1,
            learning_rate=1e-4,
            height=240,
            width=416,
            num_frames=17,
            fps=12,
        ),
    ),
    # Portrait 9:16 for vertical delivery (phones, shorts).
    "wan-1.3b-portrait": VisionConfig(
        model="wan-1.3b-t2v",
        task="t2v",
        dtype="auto",
        offload="model",
        quantization="none",
        num_inference_steps=30,
        guidance_scale=5.0,
        height=848,
        width=480,
        num_frames=49,
        fps=16,
        lora=LoraConfig(rank=32, alpha=32),
        train=TrainConfig(
            max_steps=2000,
            batch_size=1,
            learning_rate=1e-4,
            height=848,
            width=480,
            num_frames=49,
            fps=16,
        ),
    ),
    # Image-to-video: same family, much heavier, needs the image encoder.
    "wan-14b-i2v": VisionConfig(
        model="wan-14b-i2v",
        task="i2v",
        dtype="auto",
        offload="group",
        quantization="none",
        num_inference_steps=30,
        guidance_scale=5.0,
        height=480,
        width=832,
        num_frames=49,
        fps=16,
        lora=LoraConfig(rank=32, alpha=32),
        train=TrainConfig(
            max_steps=2000,
            batch_size=1,
            learning_rate=1e-4,
            height=480,
            width=832,
            num_frames=49,
            fps=16,
        ),
    ),
    # Fallback with the best-documented free-GPU training script.
    "cogvideox-2b": VisionConfig(
        model="cogvideox-2b",
        task="t2v",
        dtype="auto",
        offload="model",
        quantization="none",
        num_inference_steps=50,
        guidance_scale=6.0,
        height=480,
        width=720,
        num_frames=49,
        fps=8,
        lora=LoraConfig(rank=64, alpha=64),
        train=TrainConfig(
            max_steps=2000,
            batch_size=1,
            learning_rate=1e-4,
            height=480,
            width=720,
            num_frames=49,
            fps=8,
        ),
    ),
}


def get_config(name: str) -> VisionConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name]
