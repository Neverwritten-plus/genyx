"""Fine-tune a pretrained video foundation with LoRA on a free GPU.

The design constraints are the ones that actually bite on a 16 GB card:

* only the transformer gets adapters; the VAE and the text encoder stay frozen
* the VAE encoding and the text embedding are computed under no-grad and, for
  the text, cached
* gradient checkpointing is on by default
* bf16 autocast, optional 8-bit Adam
* the optimiser state, the adapter and the step counter are checkpointed
  together, so an interrupted run resumes instead of restarting
* checkpoints can be mirrored to persistent storage (Google Drive on Colab)

Usage:
    python3 -m honey_vision.finetune --preset wan-1.3b-t2v \
        --data /content/data/mydata --steps 2000 \
        --output honey_vision/checkpoints/lora --mirror /content/drive/MyDrive/honey
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import get_config
from .dataset import VideoCaptionDataset
from .lora import attach_lora, load_adapter_weights, save_adapter
from .pipeline import PIPELINE_CLASSES

#: How each foundation is trained: flow matching or plain epsilon prediction.
OBJECTIVES = {
    "wan-1.3b-t2v": "flow",
    "wan-14b-i2v": "flow",
    "ltxv-2b": "flow",
    "cogvideox-2b": "epsilon",
}

#: Token length each text encoder accepts.
TEXT_LENGTHS = {
    "wan-1.3b-t2v": 512,
    "wan-14b-i2v": 512,
    "ltxv-2b": 128,
    "cogvideox-2b": 226,
}


def load_components(config):
    """Load the frozen VAE and text encoder plus the trainable transformer."""

    pipeline_class = PIPELINE_CLASSES[config.facts.pipeline_class]
    module = __import__(pipeline_class[0], fromlist=[pipeline_class[1]])
    cls = getattr(module, pipeline_class[1])

    pipe = cls.from_pretrained(config.repo_id, torch_dtype=torch.bfloat16)

    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    transformer = pipe.transformer

    vae.requires_grad_(False).eval()
    text_encoder.requires_grad_(False).eval()
    for module_ in (vae, text_encoder):
        if hasattr(module_, "enable_gradient_checkpointing"):
            module_.enable_gradient_checkpointing()

    return pipe, transformer, vae, text_encoder, tokenizer


def encode_text(tokenizer, text_encoder, captions: list[str], device, max_length: int):
    """Tokenise and run the frozen text encoder."""

    inputs = tokenizer(
        captions,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        output = text_encoder(**inputs)
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        hidden = output[0]
    return hidden.float(), inputs.get("attention_mask")


def encode_video(vae, video: torch.Tensor, device):
    """Encode pixel frames into VAE latents."""

    # The transformers expect (B, C, T, H, W); the dataset produces that.
    with torch.no_grad():
        latents = vae.encode(video.to(device, dtype=vae.dtype)).latent_dist.sample()
    latents = latents.float()
    scaling = getattr(getattr(vae, "config", None), "scaling_factor", None)
    if scaling:
        latents = latents * float(scaling)
    return latents


def prepare_inputs(
    objective: str,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    scheduler=None,
):
    """Build the model input and the regression target."""

    if objective == "flow":
        # Flow matching: the path is a straight line from data to noise.
        # The timesteps are diffusion steps in [0, 1000]; the flow parameter is
        # that fraction of the way from the data to the noise.
        t = timesteps.float().view(-1, *([1] * (latents.dim() - 1))) / 1000.0
        x_t = (1.0 - t) * latents + t * noise
        target = noise - latents
        return x_t, target
    # Plain epsilon prediction.
    if scheduler is not None:
        # Use the model's own scheduler so the noise levels match training.
        return scheduler.add_noise(latents, noise, timesteps), noise
    # Fallback: the standard cosine schedule, which is what the diffusers
    # video schedulers use by default.
    alpha_bar = cosine_alpha_bar(timesteps, latents.shape[0], device=latents.device)
    alpha = alpha_bar.sqrt().view(-1, *([1] * (latents.dim() - 1)))
    sigma = (1.0 - alpha_bar).sqrt().view(-1, *([1] * (latents.dim() - 1)))
    return alpha * latents + sigma * noise, noise


def cosine_alpha_bar(timesteps: torch.Tensor, batch: int, device) -> torch.Tensor:
    """Cumulative alpha for a 1000-step cosine noise schedule."""

    steps = 1000
    offset = 0.008
    t = torch.arange(steps, device=device, dtype=torch.float32) / steps + offset
    alpha_bar = torch.cos((t / (1 + offset)) * torch.pi * 0.5).pow(2)
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = torch.clamp(1 - alpha_bar[1:] / alpha_bar[:-1], 0, 0.999)
    cumulative = torch.cumprod(1.0 - betas, dim=0)
    full = torch.cat([torch.ones(1, device=device), cumulative])
    return full[timesteps.clamp(0, steps - 1).long()]


def forward_transformer(transformer, x_t, timesteps, context, mask, objective: str):
    """Call the transformer, tolerating the different signatures in the wild."""

    import inspect

    candidates = {
        "hidden_states": x_t,
        "timestep": timesteps,
        "encoder_hidden_states": context,
        "encoder_hidden_states_mask": mask,
        "encoder_attention_mask": mask,
    }
    try:
        signature = inspect.signature(transformer.forward)
        accepted = set(signature.parameters)
        if "**kwargs" in accepted:
            kwargs = {k: v for k, v in candidates.items() if v is not None}
        else:
            kwargs = {k: v for k, v in candidates.items() if k in accepted and v is not None}
        # The Wan transformer expects the timestep scaled to the flow range.
        if objective == "flow":
            kwargs["timestep"] = timesteps.float() * 1000.0
        return transformer(**kwargs)
    except TypeError:
        return transformer(x_t, timesteps, context)


def learning_rate_at(step: int, base_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup then cosine decay."""

    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = min(max((step - warmup_steps) / max(max_steps - warmup_steps, 1), 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model, learning_rate: float, use_8bit: bool):
    """AdamW, optionally the 8-bit variant from bitsandbytes."""

    parameters = [p for p in model.parameters() if p.requires_grad]
    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(parameters, lr=learning_rate)
        except Exception as error:  # pragma: no cover - optional dependency
            print(f"[honey-vision] 8-bit Adam unavailable ({error}), using AdamW")
    return torch.optim.AdamW(parameters, lr=learning_lr)


def save_training_state(
    model,
    optimizer,
    step: int,
    output_dir: str | Path,
    mirror_dir: str | Path | None = None,
    extra: dict | None = None,
) -> Path:
    """Write adapter, optimiser state and the step counter together."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    adapter_dir = directory / "adapter"
    save_adapter(model, adapter_dir, step)

    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "extra": extra or {},
        },
        directory / "training_state.pt",
    )

    if mirror_dir:
        mirror = Path(mirror_dir)
        mirror.mkdir(parents=True, exist_ok=True)
        for source in (adapter_dir, directory / "training_state.pt"):
            target = mirror / source.name
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            else:
                shutil.copy2(source, target)
    return directory


def load_training_state(model, optimizer, path: str | Path, device) -> int:
    """Restore a run from a saved state directory."""

    directory = Path(path)
    state_file = directory / "training_state.pt"
    if not state_file.exists():
        print(f"[honey-vision] no training state at {state_file}, starting fresh")
        return 0

    payload = torch.load(state_file, map_location=device, weights_only=False)
    adapter_dir = directory / "adapter"
    if adapter_dir.exists():
        load_adapter_weights(model, adapter_dir)
        print(f"[honey-vision] restored the adapter from {adapter_dir}")
    if "optimizer" in payload and optimizer is not None:
        try:
            optimizer.load_state_dict(payload["optimizer"])
        except Exception as error:  # pragma: no cover - depends on the run
            print(f"[honey-vision] could not restore the optimiser: {error}")
    if "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"].cpu().to(torch.uint8))
    return int(payload.get("step", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune a video foundation for HONEY Vision")
    parser.add_argument("--preset", default="wan-1.3b-t2v")
    parser.add_argument("--data", required=True, help="folder with videos and metadata.csv")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--output", default="honey_vision/checkpoints/lora")
    parser.add_argument("--mirror", default="", help="second copy on persistent storage")
    parser.add_argument("--resume", default="", help="state directory to resume from")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--alpha", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=None, help="height; width follows the aspect")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-8bit-adam", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run a handful of steps and exit")
    parser.add_argument(
        "--memory-probe",
        type=int,
        default=0,
        help=(
            "run this many steps, report the peak memory the loop actually "
            "needs, then exit without training"
        ),
    )
    args = parser.parse_args()

    config = get_config(args.preset)
    train = config.train
    if args.steps is not None:
        train.max_steps = args.steps
    if args.batch_size is not None:
        train.batch_size = args.batch_size
    if args.learning_rate is not None:
        train.learning_rate = args.learning_rate
    if args.resolution is not None:
        train.height = args.resolution
        train.width = int(args.resolution * 16 / 9) // 16 * 16
    if args.frames is not None:
        train.num_frames = args.frames
    if args.output:
        train.output_dir = args.output
    if args.mirror:
        train.mirror_dir = args.mirror

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(train.seed)

    print(f"[honey-vision] fine-tuning {config.repo_id} on {device}")
    print(f"[honey-vision] objective={OBJECTIVES.get(config.model, 'flow')} "
          f"rank={args.rank or config.lora.rank} steps={train.max_steps}")

    dataset = VideoCaptionDataset(
        args.data,
        metadata=args.metadata,
        num_frames=train.num_frames,
        height=train.height,
        width=train.width,
        fps=train.fps,
        max_samples=args.max_samples,
        seed=train.seed,
    )
    if len(dataset) == 0:
        raise SystemExit(f"no videos found in {args.data} (expected metadata.csv)")
    print(f"[honey-vision] {len(dataset)} clips at {train.height}x{train.width}, "
          f"{train.num_frames} frames")

    pipe, transformer, vae, text_encoder, tokenizer = load_components(config)

    model = attach_lora(transformer, config, args.rank, args.alpha)
    model.train()
    if train.gradient_checkpointing and not args.no_gradient_checkpointing:
        if hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing()
        else:
            transformer.enable_gradient_checkpointing()

    optimizer = build_optimizer(model, train.learning_rate, train.adam_8bit and not args.no_8bit_adam)

    step = 0
    if args.resume:
        step = load_training_state(model, optimizer, args.resume, device)

    objective = OBJECTIVES.get(config.model, "flow")
    max_length = TEXT_LENGTHS.get(config.model, 512)
    text_cache: dict[str, tuple] = {}

    start_time = time.perf_counter()
    order = list(range(len(dataset)))
    cursor = 0
    model.train()

    while step < train.max_steps:
        if cursor >= len(order):
            order = list(range(len(dataset)))
            cursor = 0

        item = dataset[order[cursor]]
        cursor += 1

        video = item["video"].unsqueeze(0)
        caption = item["caption"] or "a video"

        if caption not in text_cache:
            with torch.no_grad():
                hidden, mask = encode_text(tokenizer, text_encoder, [caption], device, max_length)
            if len(text_cache) < 512:
                text_cache[caption] = (hidden.cpu(), mask.cpu() if mask is not None else None)
        else:
            hidden, mask = text_cache[caption]
            hidden = hidden.to(device)
            mask = mask.to(device) if mask is not None else None

        with torch.no_grad():
            latents = encode_video(vae, video, device)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, 1000, (latents.shape[0],), device=device, dtype=torch.long
        )

        x_t, target = prepare_inputs(
            objective, latents, noise, timesteps, scheduler=getattr(pipe, "scheduler", None)
        )

        lr = learning_rate_at(step, train.learning_rate, train.warmup_steps, train.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            model_out = forward_transformer(model, x_t, timesteps, hidden, mask, objective)
            loss = F.mse_loss(model_out.float(), target.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train.grad_clip if hasattr(train, "grad_clip") else True:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
        optimizer.step()

        step += 1
        if step % train.logging_every == 0:
            elapsed = time.perf_counter() - start_time
            peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"[honey-vision] step {step}/{train.max_steps} loss {loss.item():.4f} "
                f"lr {lr:.2e} {elapsed:.0f}s ({step / max(elapsed, 1e-6):.2f} it/s) "
                f"peak VRAM {peak:.2f} GB",
                flush=True,
            )

        if step % train.save_every == 0:
            save_training_state(
                model, optimizer, step, train.output_dir,
                train.mirror_dir or None,
                extra={"preset": args.preset, "steps": train.max_steps},
            )
            print(f"[honey-vision] checkpoint saved at step {step}", flush=True)

        if args.smoke and step >= 5:
            print("[honey-vision] smoke run finished")
            break

        if args.memory_probe and step >= args.memory_probe:
            break

    if args.memory_probe:
        # The point of the probe is the number, not the weights: how much
        # memory does one step of this configuration actually need?
        peak_allocated = (
            torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        )
        peak_reserved = (
            torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else 0.0
        )
        probe = {
            "preset": args.preset,
            "steps_run": step,
            "resolution": [train.width, train.height],
            "frames": train.num_frames,
            "batch_size": train.batch_size,
            "rank": args.rank or config.lora.rank,
            "gradient_checkpointing": train.gradient_checkpointing
            and not args.no_gradient_checkpointing,
            "peak_vram_gb": peak_allocated,
            "reserved_vram_gb": peak_reserved,
            "seconds": time.perf_counter() - start_time,
            "seconds_per_step": (time.perf_counter() - start_time) / max(step, 1),
        }
        probe_path = Path(train.output_dir) / "memory_probe.json"
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        probe_path.write_text(json.dumps(probe, indent=2))
        print(f"[honey-vision] memory probe: {json.dumps(probe)}")
        return

    save_training_state(
        model, optimizer, step, train.output_dir, train.mirror_dir or None,
        extra={"preset": args.preset, "steps": train.max_steps},
    )
    summary = {
        "preset": args.preset,
        "steps": step,
        "output_dir": train.output_dir,
        "mirror_dir": train.mirror_dir,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0,
        "seconds": time.perf_counter() - start_time,
    }
    (Path(train.output_dir) / "honey_vision_finetune.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"[honey-vision] done: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
