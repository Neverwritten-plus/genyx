"""Loading and running a pretrained video foundation for HONEY Vision.

Everything here is *inference* around a third-party model: the weights are
downloaded from the Hugging Face Hub, loaded in a memory-conscious way for a
free GPU, and sampled with a fixed seed so results are reproducible.

The diffusers import is deliberately lazy: the package must stay importable
(and testable) on a machine that only has the HONEY Core dependencies.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import VisionConfig

PIPELINE_CLASSES = {
    "WanPipeline": ("diffusers", "WanPipeline"),
    "WanImageToVideoPipeline": ("diffusers", "WanImageToVideoPipeline"),
    "CogVideoXPipeline": ("diffusers", "CogVideoXPipeline"),
    "CogVideoXImageToVideoPipeline": ("diffusers", "CogVideoXImageToVideoPipeline"),
    "LTXPipeline": ("diffusers", "LTXPipeline"),
    "LTXConditionPipeline": ("diffusers", "LTXConditionPipeline"),
}


@dataclass
class ResourceReport:
    """What one generation actually cost."""

    seconds: float = 0.0
    peak_vram_gb: float = 0.0
    reserved_vram_gb: float = 0.0
    steps: int = 0
    seconds_per_step: float = 0.0
    frames: int = 0
    resolution: tuple[int, int] = (0, 0)
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.seconds:.1f}s total, {self.seconds_per_step:.2f}s/step, "
            f"peak VRAM {self.peak_vram_gb:.2f} GB, "
            f"{self.frames} frames at {self.resolution[0]}x{self.resolution[1]}"
        )

    def as_dict(self) -> dict:
        return {
            "seconds": self.seconds,
            "seconds_per_step": self.seconds_per_step,
            "peak_vram_gb": self.peak_vram_gb,
            "reserved_vram_gb": self.reserved_vram_gb,
            "steps": self.steps,
            "frames": self.frames,
            "resolution": list(self.resolution),
            **self.extra,
        }


def torch_dtype(name: str):
    import torch

    return {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }.get(name, torch.bfloat16)


def _resolve_pipeline_class(config: VisionConfig):
    module_name, class_name = PIPELINE_CLASSES[config.facts.pipeline_class]
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


def resolve_dtype(config: VisionConfig):
    """Pick the precision for this machine and explain the choice.

    A Turing T4 (compute capability 7.5) has no native BF16 support, so the
    "auto" setting resolves to FP16 there and to BF16 on Ampere and newer.
    """

    from .precision import select_precision

    if config.dtype == "auto":
        policy = select_precision()
        return policy.torch_dtype, policy
    return torch_dtype(config.dtype), None


def _is_corrupt_weights(error: BaseException) -> bool:
    """True when the error is a truncated or corrupt safetensors file.

    A download that ran out of disk (or was interrupted) leaves a partial
    `.safetensors`, and diffusers reports it as a header that is too large.
    """

    text = str(error).lower()
    return "header too large" in text or "deserializing header" in text


def _clear_cached_repo(repo_id: str) -> str | None:
    """Delete a corrupt snapshot from the Hub cache. Returns the path removed."""

    import shutil

    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:  # pragma: no cover - older hub
        return None

    target = Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        return str(target)
    return None


def _load_pipeline(pipeline_class, config: VisionConfig, load_kwargs: dict):
    """Load the fp16 variant when the repo has it, otherwise the plain files."""

    errors: list[str] = []
    for attempt in ("variant", "plain"):
        try:
            if attempt == "variant":
                return pipeline_class.from_pretrained(
                    config.repo_id, variant="fp16", **load_kwargs
                )
            return pipeline_class.from_pretrained(config.repo_id, **load_kwargs)
        except Exception as error:  # pragma: no cover - depends on the hub
            errors.append(f"{attempt}: {error}")
    raise RuntimeError(
        f"could not load {config.repo_id} ({config.facts.pipeline_class}):\n"
        + "\n".join(errors)
    )


def build_pipeline(config: VisionConfig, device: str = "cuda"):
    """Load a foundation model with the memory strategy the config asks for.

    The order matters: the pipeline is built on the CPU in the target dtype,
    then offload is enabled, and only then is it moved to the GPU. That keeps
    the peak host memory close to the model size instead of the model size
    plus a GPU copy.
    """

    import torch

    pipeline_class = _resolve_pipeline_class(config)
    dtype, policy = resolve_dtype(config)
    if policy is not None:
        print(f"[honey-vision] precision: {policy.dtype_name} ({policy.reason})")

    kwargs: dict = {"torch_dtype": dtype}
    if config.local_dir:
        kwargs["local_files_only"] = False

    quantization_config = None
    if config.quantization != "none":
        quantization_config = _build_quantization(config.quantization)

    load_kwargs = dict(kwargs)
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    try:
        pipe = _load_pipeline(pipeline_class, config, load_kwargs)
    except RuntimeError as error:
        # A truncated download is recoverable: drop the bad snapshot and fetch
        # it again rather than failing the whole request with a cryptic message.
        if not _is_corrupt_weights(error):
            raise
        removed = _clear_cached_repo(config.repo_id)
        if removed is None:
            raise
        print(
            f"[honey-vision] the cached weights at {removed} were truncated; "
            "cleared them and downloading again"
        )
        pipe = _load_pipeline(pipeline_class, config, load_kwargs)

    if config.vae_tiling and hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    _apply_offload(pipe, config, device)

    pipe.set_progress_bar_config(disable=True)
    return pipe


def _build_quantization(kind: str):
    """Build a diffusers quantisation config for int8 or nf4."""

    try:
        from diffusers.quantization import PipelineQuantizationConfig
    except ImportError as error:  # pragma: no cover - version dependent
        raise RuntimeError(
            "quantisation needs a recent diffusers (pip install -U diffusers)"
        ) from error

    if kind == "int8":
        return PipelineQuantizationConfig(
            quant_backend="bitsandbytes_8bit",
            pipeline_class="AutoPipelineForText2Video",
        )
    if kind == "nf4":
        return PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            pipeline_class="AutoPipelineForText2Video",
        )
    raise ValueError(f"unknown quantisation {kind!r}")


def _apply_offload(pipe, config: VisionConfig, device: str) -> None:
    """Move weights between CPU and GPU to stay inside a small VRAM budget."""

    if device != "cuda":
        pipe.to(device)
        return

    if config.offload == "model":
        pipe.enable_model_cpu_offload()
        return
    if config.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
        return
    if config.offload == "group":
        # Group offloading moves whole transformer blocks at a time, which is
        # faster than sequential offload and needs less host memory than
        # keeping the whole model resident.
        applied = False
        for component in ("transformer", "unet"):
            module = getattr(pipe, component, None)
            if module is None or not hasattr(module, "enable_group_offload"):
                continue
            try:
                module.enable_group_offload(
                    onload_device=torch_device("cuda"),
                    offload_device=torch_device("cpu"),
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    use_stream=True,
                )
                applied = True
            except Exception as error:  # pragma: no cover - version dependent
                print(f"[honey-vision] group offload unavailable: {error}")
        if applied:
            return
        pipe.enable_model_cpu_offload()
        return

    pipe.to("cuda")


def torch_device(name: str):
    import torch

    return torch.device(name)


def load_lora_adapter(pipe, adapter_path: str | Path):
    """Attach a trained LoRA adapter to a loaded pipeline."""

    path = Path(adapter_path)
    if not path.exists():
        raise FileNotFoundError(f"no LoRA adapter at {path}")

    if hasattr(pipe, "load_lora_weights"):
        pipe.load_lora_weights(str(path))
        return pipe
    raise RuntimeError(
        f"{type(pipe).__name__} does not support LoRA loading in this diffusers version"
    )


#: Pipelines are kept between requests. The weights are tens of gigabytes and
#: reading them back from the disk cache for every clip costs minutes of the
#: user's free GPU time, so one pipeline is kept per configuration.
_PIPELINES: dict = {}
_PIPELINE_LOCK = threading.Lock()


def get_pipeline(
    config: VisionConfig,
    device: str = "cuda",
    adapter: str | Path | None = None,
):
    """Return a pipeline for this configuration, building it only once.

    The pipeline is cached per (weights, precision, offload strategy,
    quantisation, adapter). Two requests with the same configuration share
    one set of weights on the GPU.
    """

    key = (
        config.repo_id,
        config.task,
        config.dtype,
        config.offload,
        config.quantization,
        device,
        str(adapter or ""),
    )

    with _PIPELINE_LOCK:
        cached = _PIPELINES.get(key)
    if cached is not None:
        return cached

    pipe = build_pipeline(config, device=device)
    if adapter:
        load_lora_adapter(pipe, adapter)

    with _PIPELINE_LOCK:
        _PIPELINES.setdefault(key, pipe)
        return _PIPELINES[key]


def generate(
    pipe,
    config: VisionConfig,
    prompt: str,
    negative_prompt: str = "",
    image=None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    height: int | None = None,
    width: int | None = None,
    num_frames: int | None = None,
    seed: int | None = None,
    device: str = "cuda",
):
    """Sample one clip and report what it cost.

    Returns `(frames, report)` where frames is a uint8 array shaped
    `(T, H, W, 3)`.
    """

    import torch

    steps = steps or config.num_inference_steps
    guidance_scale = config.guidance_scale if guidance_scale is None else guidance_scale
    height = height or config.height
    width = width or config.width
    num_frames = num_frames or config.num_frames
    seed = config.seed if seed is None else seed

    generator = torch.Generator(device="cpu").manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    call: dict = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
    }
    if negative_prompt:
        call["negative_prompt"] = negative_prompt
    if image is not None:
        call["image"] = image

    start = time.perf_counter()
    with torch.inference_mode():
        output = pipe(**call)
    elapsed = time.perf_counter() - start

    frames = _extract_frames(output)
    report = ResourceReport(
        seconds=elapsed,
        peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
        reserved_vram_gb=torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0,
        steps=steps,
        seconds_per_step=elapsed / max(steps, 1),
        frames=frames.shape[0],
        resolution=(frames.shape[1], frames.shape[2]),
        extra={"model": config.model, "task": config.task, "seed": seed},
    )
    return frames, report


def recovery_ladder(config: VisionConfig) -> list[dict]:
    """Ordered fallbacks to try when a generation runs out of memory.

    Each rung gives up the least important thing first: sampling steps, then
    frames, then resolution, then precision, then the offload strategy.
    The rungs that change how the pipeline is built are marked so the caller
    knows it has to rebuild the pipeline rather than just call it again.
    """

    ladder: list[dict] = []

    if config.num_inference_steps > 20:
        ladder.append(
            {
                "name": "fewer-steps",
                "steps": 20,
                "rebuild": False,
                "detail": "sampling steps reduced to 20",
            }
        )

    for frames in (33, 17):
        if frames < config.num_frames:
            ladder.append(
                {
                    "name": "fewer-frames",
                    "num_frames": frames,
                    "rebuild": False,
                    "detail": f"frame count reduced to {frames}",
                }
            )

    for scale in (0.75, 0.5):
        width = int(config.width * scale) // 16 * 16
        height = int(config.height * scale) // 16 * 16
        if width < config.width and height < config.height:
            ladder.append(
                {
                    "name": "lower-resolution",
                    "width": width,
                    "height": height,
                    "rebuild": False,
                    "detail": f"resolution reduced to {width}x{height}",
                }
            )

    if config.quantization == "none":
        ladder.append(
            {
                "name": "int8-quantization",
                "quantization": "int8",
                "rebuild": True,
                "detail": "the transformer loaded in int8",
            }
        )

    if config.offload != "sequential":
        ladder.append(
            {
                "name": "sequential-offload",
                "offload": "sequential",
                "rebuild": True,
                "detail": "weights moved one module at a time",
            }
        )

    return ladder


def apply_recovery(config: VisionConfig, rung: dict) -> VisionConfig:
    """Return a copy of the config with one recovery rung applied."""

    from dataclasses import replace

    changes = {
        key: value
        for key, value in rung.items()
        if key not in {"name", "rebuild", "detail"}
    }
    return replace(config, **changes)


def generate_with_recovery(
    pipe,
    config: VisionConfig,
    prompt: str,
    build_pipe=None,
    negative_prompt: str = "",
    image=None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    height: int | None = None,
    width: int | None = None,
    num_frames: int | None = None,
    seed: int | None = None,
    device: str = "cuda",
) -> tuple[np.ndarray, ResourceReport]:
    """Generate a clip, backing off through the recovery ladder on OOM.

    `build_pipe` is called when a rung changes how the pipeline itself is
    constructed (quantisation or the offload strategy); without it those
    rungs are skipped.
    """

    import torch

    ladder = recovery_ladder(config)
    attempt = 0
    recoveries: list[str] = []

    while True:
        try:
            frames, report = generate(
                pipe,
                config,
                prompt,
                negative_prompt=negative_prompt,
                image=image,
                steps=steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                num_frames=num_frames,
                seed=seed,
                device=device,
            )
            report.extra["recoveries"] = recoveries
            report.extra["attempts"] = attempt + 1
            return frames, report
        except torch.cuda.OutOfMemoryError as error:
            if attempt >= len(ladder):
                raise RuntimeError(
                    "out of memory and the recovery ladder is exhausted: "
                    + str(error)
                ) from error

            rung = ladder[attempt]
            attempt += 1
            if rung.get("rebuild") and build_pipe is None:
                continue

            print(
                f"[honey-vision] out of memory; recovery {rung['name']}: {rung['detail']}",
                flush=True,
            )
            recoveries.append(f"{rung['name']}: {rung['detail']}")

            # The new settings override the caller's arguments too.
            steps = rung.get("steps", steps)
            height = rung.get("height", height)
            width = rung.get("width", width)
            num_frames = rung.get("num_frames", num_frames)

            config = apply_recovery(config, rung)
            if rung.get("rebuild"):
                pipe = build_pipe(config)
            else:
                torch.cuda.empty_cache()


def save_result(
    output_path: str | Path,
    frames: np.ndarray,
    report: ResourceReport,
    fps: int,
    report_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write the clip and its measurements, immediately.

    A notebook that disconnects mid-run must not lose the clips it already
    produced, so the video and the JSON report are written as soon as the
    clip exists rather than at the end of the session.
    """

    import json

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = write_video(output_path, frames, fps=fps)

    report_path = Path(report_path) if report_path else written.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.as_dict(), indent=2))
    return written, report_path


def _extract_frames(output) -> np.ndarray:
    """Normalise the different pipeline output shapes into (T, H, W, 3) uint8."""

    frames = getattr(output, "frames", None)
    if frames is None:
        frames = output[0]
    if isinstance(frames, list) and frames and isinstance(frames[0], list):
        frames = frames[0]

    array = np.asarray(frames)
    if array.ndim == 5:  # (B, T, H, W, C)
        array = array[0]
    if array.dtype != np.uint8:
        # diffusers hands back floats in 0..1. Casting those straight to
        # uint8 turns every pixel into zero, which is a black clip that looks
        # like a successful generation.
        if array.size and np.issubdtype(array.dtype, np.floating):
            if not bool(np.isfinite(array).all()):
                raise RuntimeError(
                    "the sampler produced non-finite pixels; the request is "
                    "too large for this GPU. Ask for fewer frames or a "
                    "smaller size."
                )
            if float(np.nanmax(array)) <= 1.0:
                array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def write_video(path: str | Path, frames: np.ndarray, fps: int) -> Path:
    """Write frames to an MP4 using the HONEY Core encoder."""

    from honey.media import write_video as write

    return write(path, frames, fps=fps)
