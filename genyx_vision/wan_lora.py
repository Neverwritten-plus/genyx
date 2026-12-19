"""Convert a musubi-tuner Wan LoRA into the PEFT adapter the studio serves.

musubi-tuner writes an sd-scripts style LoRA: one entry per module, with the
weight matrices named ``lora_down`` and ``lora_up`` and the rank and the alpha
stored beside them. The studio's worker runs Wan through ``diffusers``, whose
adapter is a PEFT LoRA: ``lora_A`` and ``lora_B`` under the module's own path,
with the alpha carried by the adapter configuration.

The two formats describe the same update, so the conversion is a rename and
one multiplication. musubi applies

    (up @ down) * alpha / rank

to the weight, and so does PEFT -- but PEFT only learns the alpha from the
configuration it is given, and diffusers builds that configuration itself when
it loads an adapter into a pipeline. Without a recorded alpha it falls back to
``alpha == rank``, which would scale the update by twice what musubi applies.

So the scale is folded into the tensors, exactly the way diffusers folds it in
when it converts a musubi adapter itself: ``lora_A`` carries ``alpha / rank``
and the configuration declares ``alpha == rank``, which means scale one. The
conversion is then identical whether diffusers reads our file or its own
converted one.

The module names differ because the two libraries describe the same block
differently: musubi names the attention projections after the original Wan
implementation (``self_attn_q``), diffusers names them after the module they
live in (``attn1.to_q``). The table below is the whole translation.

Usage:

    python3 -m genyx_vision.wan_lora --input honey-wan13b-lora.safetensors \
        --output genyx_vision/checkpoints/lora/adapter
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: musubi module name -> diffusers module path, inside one transformer block.
MODULE_MAP: dict[str, str] = {
    "self_attn_q": "attn1.to_q",
    "self_attn_k": "attn1.to_k",
    "self_attn_v": "attn1.to_v",
    "self_attn_o": "attn1.to_out.0",
    "cross_attn_q": "attn2.to_q",
    "cross_attn_k": "attn2.to_k",
    "cross_attn_v": "attn2.to_v",
    "cross_attn_o": "attn2.to_out.0",
    "ffn_0": "ffn.net.0.proj",
    "ffn_2": "ffn.net.2",
}

#: The modules the adapter touches, as PEFT's target list spells them.
TARGET_MODULES: list[str] = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
]

_KEY = re.compile(
    r"^lora_unet_blocks_(\d+)_(?P<module>[a-z0-9_]+)\.(?P<part>lora_down|lora_up)\.weight$"
)

#: The prefix diffusers gives to a LoRA attached to a pipeline's transformer.
#: This is the form ``WanPipeline.load_lora_weights`` expects, and it is also
#: the form diffusers writes when it converts a musubi adapter itself.
PIPELINE_PREFIX = "transformer."


class ConversionError(RuntimeError):
    """Raised when the checkpoint is not the LoRA we know how to convert."""


def parse_key(key: str) -> tuple[int, str, str] | None:
    """Split a musubi key into the block index, the module and the half.

    Returns ``None`` for anything that is not a weight matrix (the alpha
    entries, for instance, which are read separately).
    """

    match = _KEY.match(key)
    if match is None:
        return None
    module = match.group("module")
    if module not in MODULE_MAP:
        return None
    part = "lora_A" if match.group("part") == "lora_down" else "lora_B"
    return int(match.group(1)), MODULE_MAP[module], part


def target_path(block: int, module: str, part: str) -> str:
    """The key for one weight matrix.

    The prefix is the one diffusers uses for a pipeline's transformer, so the
    converted directory can be handed straight to ``load_lora_weights``. The
    PEFT spelling (``base_model.model.``) is applied when the weights are
    loaded into a wrapped model instead.
    """

    return f"{PIPELINE_PREFIX}blocks.{block}.{module}.{part}.weight"


def split_scale(scale: float) -> tuple[float, float]:
    """Split a LoRA scale over the two matrices, the way diffusers does.

    The product of the two factors is the scale, so the update is unchanged;
    the split only keeps the two matrices within range of each other.
    """

    scale_down = scale
    scale_up = 1.0
    while scale_down * 2 < scale_up:
        scale_down *= 2
        scale_up /= 2
    return scale_down, scale_up


def convert_state(state: dict) -> tuple[dict, dict]:
    """Convert a musubi state dict.

    The alpha is folded into ``lora_A`` so that the update the studio applies
    is the same one musubi applied, whatever configuration the loader builds
    for itself.

    Returns the PEFT weights and a small summary: the rank, the alpha and how
    many modules were converted.
    """

    weights: dict[str, "object"] = {}
    halves: dict[tuple[int, str], dict[str, "object"]] = {}
    alphas: dict[tuple[int, str], float] = {}
    unmapped: list[str] = []

    for key, value in state.items():
        if key.endswith(".alpha"):
            parsed_alpha = parse_key(key.replace(".alpha", ".lora_down.weight"))
            if parsed_alpha is not None:
                block, module, _ = parsed_alpha
                alphas[(block, module)] = float(value.reshape(-1)[0])
            continue
        parsed = parse_key(key)
        if parsed is None:
            if ".lora_down.weight" in key or ".lora_up.weight" in key:
                unmapped.append(key)
            continue
        block, module, part = parsed
        halves.setdefault((block, module), {})[part] = value

    if not halves:
        raise ConversionError(
            "no musubi LoRA weights found; this file does not look like a "
            "musubi-tuner Wan adapter"
        )
    if unmapped:
        # A weight that cannot be translated would be dropped silently, and
        # the adapter would look complete while missing part of the model.
        raise ConversionError(
            f"{len(unmapped)} weights have no diffusers equivalent, starting "
            f"with {unmapped[0]}. Known modules: {sorted(MODULE_MAP)}"
        )

    rank = None
    first_alpha = None
    for (block, module), pair in halves.items():
        if "lora_A" not in pair or "lora_B" not in pair:
            raise ConversionError(
                f"module {module} in block {block} is missing one of its two "
                "matrices"
            )
        down = pair["lora_A"]
        up = pair["lora_B"]
        module_rank = int(down.shape[0])
        alpha = alphas.get((block, module))
        if alpha is None:
            raise ConversionError(
                f"module {module} in block {block} has no alpha; the scale of "
                "the update would be unknown"
            )
        scale_down, scale_up = split_scale(alpha / module_rank)
        weights[target_path(block, module, "lora_A")] = down * scale_down
        weights[target_path(block, module, "lora_B")] = up * scale_up
        if rank is None:
            rank = module_rank
            first_alpha = alpha
        elif rank != module_rank:
            raise ConversionError(
                f"the checkpoint mixes ranks ({rank} and {module_rank}); the "
                "conversion needs one rank per adapter"
            )

    modules = set(halves)
    summary = {
        "rank": rank,
        "alpha": first_alpha,
        "modules": len(modules),
        "blocks": len({block for block, _ in modules}),
    }
    return weights, summary


#: The key diffusers reads the adapter configuration from in the safetensors
#: header. It is not used: diffusers strips that header's keys by the
#: component prefix before it reads them, so a configuration written there does
#: not survive the trip into the PEFT configuration.
METADATA_KEY = "lora_adapter_metadata"



def build_config(summary: dict, base_model: str) -> dict:
    """The PEFT adapter configuration for the converted weights.

    The scale already lives in the tensors, so the configuration declares
    ``alpha == rank`` -- scale one -- and the original alpha is recorded
    beside it for anything that wants to know what the adapter was trained
    with.
    """

    rank = summary.get("rank") or 32
    alpha = summary.get("alpha")
    return {
        "peft_type": "LORA",
        "task_type": None,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(TARGET_MODULES),
        "fan_in_fan_out": False,
        "inference_mode": True,
        "base_model_name_or_path": base_model,
        "modules_to_save": None,
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "use_dora": False,
        "use_rslora": False,
        "revision": None,
        "target_parameters": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "loftq_config": {},
        "honey_vision": {
            "source": "musubi-tuner",
            "alpha": int(alpha) if alpha else rank,
            "rank": rank,
            "scale": (float(alpha) / rank) if alpha else 1.0,
            "note": "the scale is folded into lora_A; lora_alpha == rank",
        },
    }


def convert_file(
    source: str | Path,
    destination: str | Path,
    base_model: str = "Wan-AI/Wan2.1-T2V-1.3B",
) -> Path:
    """Convert a musubi LoRA file into a PEFT adapter directory."""

    import torch
    from safetensors.torch import load_file, save_file

    source = Path(source)
    destination = Path(destination)
    if not source.exists():
        raise FileNotFoundError(source)

    state = load_file(str(source))
    weights, summary = convert_state(state)
    config = build_config(summary, base_model)

    destination.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous().to(torch.float32) for key, value in weights.items()},
        str(destination / "adapter_model.safetensors"),
    )
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2))
    (destination / "genyx_vision_state.json").write_text(
        json.dumps({"step": 0, "source": str(source), **summary}, indent=2)
    )

    print(
        "[genyx-vision] converted {modules} modules across {blocks} blocks "
        "(rank {rank}, alpha {alpha}) -> {destination}".format(
            destination=destination, **summary
        )
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a musubi-tuner Wan LoRA into a PEFT adapter"
    )
    parser.add_argument("--input", required=True, help="the musubi LoRA file")
    parser.add_argument("--output", required=True, help="the adapter directory to write")
    parser.add_argument(
        "--base-model",
        default="Wan-AI/Wan2.1-T2V-1.3B",
        help="the model the adapter belongs to",
    )
    args = parser.parse_args()
    convert_file(args.input, args.output, args.base_model)


if __name__ == "__main__":
    main()
