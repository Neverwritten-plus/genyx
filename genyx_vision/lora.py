"""LoRA helpers for GENYX Vision.

The adapter is attached to the transformer of the foundation model only. The
VAE and the text encoder stay frozen, which is what keeps the memory
footprint small enough for a free GPU and what keeps the pretrained
capabilities (prompt following, motion) intact while the adapter teaches the
model a new style, subject or motion pattern.
"""

from __future__ import annotations

from pathlib import Path

#: Target modules per architecture. The names are the diffusers module names,
#: which the Wan, CogVideoX and LTX transformers share.
DEFAULT_TARGETS: tuple[str, ...] = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)

#: Architecture-specific overrides where the default names do not apply.
ARCH_TARGETS: dict[str, tuple[str, ...]] = {
    "wan-1.3b-t2v": ("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"),
    "wan-14b-i2v": ("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"),
    "cogvideox-2b": ("to_q", "to_k", "to_v", "to_out.0"),
    "ltxv-2b": ("to_q", "to_k", "to_v", "to_out.0"),
}


def target_modules_for(model: str, override: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Resolve the modules a LoRA adapter should be attached to."""

    if override:
        return tuple(override)
    return ARCH_TARGETS.get(model, DEFAULT_TARGETS)


def build_peft_config(config, rank: int | None = None, alpha: int | None = None):
    """Create a PEFT LoRA configuration for the given vision config."""

    from peft import LoraConfig

    lora = config.lora
    return LoraConfig(
        r=rank if rank is not None else lora.rank,
        lora_alpha=alpha if alpha is not None else lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(target_modules_for(config.model, lora.target_modules)),
        bias="none",
        init_lora_weights=True,
    )


def attach_lora(transformer, config, rank: int | None = None, alpha: int | None = None):
    """Wrap the transformer in a PEFT model with LoRA adapters."""

    from peft import get_peft_model

    peft_config = build_peft_config(config, rank, alpha)
    model = get_peft_model(transformer, peft_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model


def save_adapter(model, output_dir: str | Path, step: int) -> Path:
    """Write the adapter weights and a small training-state file."""

    import json
    import torch

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(directory))
    state = {
        "step": step,
        "modules": list(target_modules_for("")),
    }
    (directory / "genyx_vision_state.json").write_text(json.dumps(state, indent=2))
    return directory


def normalise_adapter_keys(state: dict) -> dict:
    """Bring adapter keys into the shape the wrapped model expects.

    PEFT names an adapter after the module it was attached to, so the same
    adapter is spelled differently depending on whether the transformer was
    wrapped on its own or as part of a pipeline. The weights are the same
    either way, so the prefix is rewritten here rather than silently failing
    to load.
    """

    if not state:
        return state
    for prefix in (
        "base_model.model.transformer.",
        "base_model.model.diffusion_model.",
    ):
        if all(key.startswith(prefix) for key in state):
            return {
                f"base_model.model.{key[len(prefix) :]}": value
                for key, value in state.items()
            }
    if all(key.startswith("transformer.") for key in state):
        # The spelling diffusers uses for a pipeline's transformer.
        return {
            f"base_model.model.{key[len('transformer.') :]}": value
            for key, value in state.items()
        }
    if not any(key.startswith("base_model.model.") for key in state):
        return {f"base_model.model.{key}": value for key, value in state.items()}
    return state


def _model_lora_scale(model) -> float:
    """The factor a PEFT-wrapped model applies to an adapter's matrices."""

    configs = getattr(model, "peft_config", None)
    if not configs:
        return 1.0
    config = next(iter(configs.values()))
    rank = getattr(config, "r", 0) or 0
    alpha = getattr(config, "lora_alpha", None)
    if not rank or alpha is None:
        return 1.0
    return float(alpha) / float(rank)


def load_adapter_weights(model, path: str | Path) -> None:
    """Load adapter weights into a PEFT-wrapped model.

    The load is checked: an adapter whose keys do not match the model would
    otherwise be accepted silently, and the studio would serve the base model
    while claiming to serve the adapter.

    The model's own scaling is undone first. The adapters the studio serves
    carry their scale inside the matrices, so the model has to apply exactly
    the scale it was built with -- one -- or the update is applied twice.
    """

    import torch
    from safetensors.torch import load_file

    directory = Path(path)
    weights_file = directory / "adapter_model.safetensors"
    if weights_file.exists():
        state = load_file(str(weights_file))
    else:
        state = torch.load(directory / "adapter_model.bin", map_location="cpu")
    state = normalise_adapter_keys(state)

    scale = _model_lora_scale(model)
    if abs(scale - 1.0) > 1e-9:
        factor = 1.0 / scale
        state = {
            key: (value * factor if key.endswith("lora_A.weight") else value)
            for key, value in state.items()
        }
        print(
            f"[genyx-vision] the model scales adapters by {scale:.3f}; the "
            "adapter's own scale was kept"
        )

    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys:
        print(f"[genyx-vision] unexpected adapter keys: {missing.unexpected_keys[:5]}")

    own = model.state_dict()
    matched = sum(1 for key in state if key in own)
    if matched == 0:
        raise RuntimeError(
            f"the adapter at {directory} does not match this model: none of its "
            f"{len(state)} keys are part of the model. First key: {next(iter(state))}"
        )
    print(f"[genyx-vision] loaded {matched} adapter tensors from {directory}")


def merge_adapter(pipe, adapter_path: str | Path):
    """Merge the adapter into the transformer for faster inference."""

    directory = Path(adapter_path)
    config_file = directory / "adapter_config.json"
    weights_file = directory / "adapter_model.safetensors"
    if not config_file.exists() or not weights_file.exists():
        raise FileNotFoundError(f"{directory} is not a LoRA adapter directory")

    if hasattr(pipe, "load_lora_weights"):
        pipe.load_lora_weights(str(directory))
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return pipe
    if hasattr(transformer, "merge_adapter"):
        try:
            transformer.merge_adapter()
        except Exception as error:  # pragma: no cover - version dependent
            print(f"[genyx-vision] could not merge the adapter: {error}")
    return pipe


def count_trainable(model) -> tuple[int, int]:
    """Return (trainable parameters, total parameters)."""

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
