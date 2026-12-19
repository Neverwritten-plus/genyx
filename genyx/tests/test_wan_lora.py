"""Self-tests for the musubi-to-PEFT LoRA conversion.

Run with:

    python3 -m unittest discover -s honey/tests -t .

The converter sits between two libraries that spell the same adapter
differently, and a mistake in it is silent: the adapter would load into
nothing and the studio would serve the base model while claiming to serve the
adapter. The tests therefore check the exact key translation and the scaling
contract, not only that the function returns without raising.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from genyx_vision.lora import normalise_adapter_keys
from genyx_vision.wan_lora import (
    MODULE_MAP,
    TARGET_MODULES,
    ConversionError,
    build_config,
    convert_file,
    convert_state,
    parse_key,
)


def _musubi_state(blocks: int = 2, rank: int = 32, dim: int = 1536) -> dict:
    """A musubi-shaped checkpoint: lora_down, lora_up and alpha per module."""

    state: dict[str, torch.Tensor] = {}
    for block in range(blocks):
        for module in MODULE_MAP:
            name = f"lora_unet_blocks_{block}_{module}"
            state[f"{name}.lora_down.weight"] = torch.randn(rank, dim) * 0.01
            state[f"{name}.lora_up.weight"] = torch.randn(dim, rank) * 0.01
            state[f"{name}.alpha"] = torch.tensor(16.0)
    return state


class ConversionTests(unittest.TestCase):
    def test_key_translation(self) -> None:
        self.assertEqual(
            parse_key("lora_unet_blocks_3_self_attn_q.lora_down.weight"),
            (3, "attn1.to_q", "lora_A"),
        )
        self.assertEqual(
            parse_key("lora_unet_blocks_3_cross_attn_o.lora_up.weight"),
            (3, "attn2.to_out.0", "lora_B"),
        )
        self.assertEqual(
            parse_key("lora_unet_blocks_3_ffn_0.lora_down.weight"),
            (3, "ffn.net.0.proj", "lora_A"),
        )
        self.assertEqual(
            parse_key("lora_unet_blocks_3_ffn_2.lora_up.weight"),
            (3, "ffn.net.2", "lora_B"),
        )

    def test_unknown_keys_are_ignored(self) -> None:
        self.assertIsNone(parse_key("lora_unet_blocks_3_something_else.lora_down.weight"))
        self.assertIsNone(parse_key("lora_unet_blocks_3_self_attn_q.alpha"))
        self.assertIsNone(parse_key("some_other_key"))

    def test_every_module_is_covered(self) -> None:
        state = _musubi_state(blocks=1)
        weights, summary = convert_state(state)
        # Two matrices per module, ten modules per block.
        self.assertEqual(len(weights), 20)
        self.assertEqual(summary["modules"], 10)
        self.assertEqual(summary["blocks"], 1)
        self.assertEqual(summary["rank"], 32)
        self.assertEqual(summary["alpha"], 16.0)

    def test_shapes_survive_the_rename(self) -> None:
        state = _musubi_state(blocks=1, rank=8, dim=64)
        weights, _ = convert_state(state)
        key = "transformer.blocks.0.attn1.to_q.lora_A.weight"
        self.assertIn(key, weights)
        self.assertEqual(tuple(weights[key].shape), (8, 64))
        key = "transformer.blocks.0.attn1.to_q.lora_B.weight"
        self.assertEqual(tuple(weights[key].shape), (64, 8))

    def test_config_carries_the_rank_and_alpha(self) -> None:
        state = _musubi_state(blocks=1, rank=32)
        _, summary = convert_state(state)
        config = build_config(summary, "Wan-AI/Wan2.1-T2V-1.3B")
        self.assertEqual(config["r"], 32)
        # The scale is in the tensors, so the configuration says scale one and
        # the alpha the adapter was trained with is kept for the record.
        self.assertEqual(config["lora_alpha"], 32)
        self.assertEqual(config["honey_vision"]["alpha"], 16)
        self.assertEqual(config["peft_type"], "LORA")
        self.assertEqual(config["target_modules"], TARGET_MODULES)

    def test_a_file_that_is_not_a_lora_is_refused(self) -> None:
        with self.assertRaises(ConversionError):
            convert_state({"readme": torch.zeros(3)})

    def test_a_weight_without_an_equivalent_is_refused(self) -> None:
        state = _musubi_state(blocks=1)
        state["lora_unet_blocks_0_unknown_module.lora_down.weight"] = torch.randn(4, 4)
        with self.assertRaises(ConversionError):
            convert_state(state)

    def test_conversion_writes_a_peft_adapter(self) -> None:
        from safetensors.torch import load_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "musubi.safetensors"
            from safetensors.torch import save_file

            save_file(
                {key: value.contiguous() for key, value in _musubi_state(blocks=1).items()},
                str(source),
            )
            destination = root / "adapter"
            convert_file(source, destination)

            self.assertTrue((destination / "adapter_model.safetensors").exists())
            self.assertTrue((destination / "adapter_config.json").exists())
            weights = load_file(str(destination / "adapter_model.safetensors"))
            self.assertIn("transformer.blocks.0.attn2.to_out.0.lora_B.weight", weights)

    def test_the_scale_is_folded_into_the_weights(self) -> None:
        """The loader builds its own configuration, so the scale must be in the tensors."""

        from safetensors.torch import load_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "musubi.safetensors"
            from safetensors.torch import save_file

            state = _musubi_state(blocks=1, rank=32)
            save_file({k: v.contiguous() for k, v in state.items()}, str(source))
            destination = root / "adapter"
            convert_file(source, destination)

            weights = load_file(str(destination / "adapter_model.safetensors"))
            down = state["lora_unet_blocks_0_self_attn_q.lora_down.weight"]
            up = state["lora_unet_blocks_0_self_attn_q.lora_up.weight"]
            converted_a = weights["transformer.blocks.0.attn1.to_q.lora_A.weight"]
            converted_b = weights["transformer.blocks.0.attn1.to_q.lora_B.weight"]

            # musubi applies alpha / rank, so the product of the two matrices
            # has to carry that factor for the update to be the same one.
            expected = (up @ down) * (16.0 / 32)
            got = converted_b @ converted_a
            self.assertTrue(torch.allclose(expected, got, atol=1e-4))

    def test_the_configuration_declares_a_scale_of_one(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "musubi.safetensors"
            from safetensors.torch import save_file

            save_file(
                {k: v.contiguous() for k, v in _musubi_state(blocks=1).items()},
                str(source),
            )
            destination = root / "adapter"
            convert_file(source, destination)

            config = json.loads((destination / "adapter_config.json").read_text())
            self.assertEqual(config["r"], 32)
            self.assertEqual(config["lora_alpha"], 32)
            # The alpha the adapter was trained with is kept for the record.
            self.assertEqual(config["honey_vision"]["alpha"], 16)
            self.assertEqual(config["honey_vision"]["scale"], 0.5)

    def test_a_module_without_an_alpha_is_refused(self) -> None:
        state = _musubi_state(blocks=1)
        state.pop("lora_unet_blocks_0_self_attn_q.alpha")
        with self.assertRaises(ConversionError):
            convert_state(state)


class NormaliseTests(unittest.TestCase):
    def test_pipeline_prefix_is_rewritten(self) -> None:
        state = {"base_model.model.transformer.blocks.0.attn1.to_q.lora_A.weight": 1}
        fixed = normalise_adapter_keys(state)
        self.assertIn("base_model.model.blocks.0.attn1.to_q.lora_A.weight", fixed)

    def test_missing_prefix_is_added(self) -> None:
        state = {"blocks.0.attn1.to_q.lora_A.weight": 1}
        fixed = normalise_adapter_keys(state)
        self.assertIn("base_model.model.blocks.0.attn1.to_q.lora_A.weight", fixed)

    def test_a_correct_prefix_is_left_alone(self) -> None:
        state = {"base_model.model.blocks.0.attn1.to_q.lora_A.weight": 1}
        self.assertEqual(normalise_adapter_keys(state), state)

    def test_the_diffusers_pipeline_prefix_is_rewritten(self) -> None:
        state = {"transformer.blocks.0.attn1.to_q.lora_A.weight": 1}
        fixed = normalise_adapter_keys(state)
        self.assertIn("base_model.model.blocks.0.attn1.to_q.lora_A.weight", fixed)


if __name__ == "__main__":
    unittest.main()
