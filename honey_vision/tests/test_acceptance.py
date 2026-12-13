"""Tests for the HONEY Vision acceptance machinery.

These cover the parts that decide whether a GPU run succeeds or fails:
the precision policy, the preflight checks, the download plan, the
out-of-memory ladder, the benchmark comparison and the API contract.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from honey_vision.api import LIMITS, RequestError, VideoRequest, validate
from honey_vision.benchmark import (
    LAST_SIGNAL_PROMPTS,
    PORTRAIT_PROMPTS,
    PROMPT_SUITES,
    STANDARD_PROMPTS,
    compare,
    validate_baseline,
)
from honey_vision.config import PRESETS, get_config
from honey_vision.download import plan_download
from honey_vision.pipeline import (
    ResourceReport,
    apply_recovery,
    recovery_ladder,
    save_result,
)
from honey_vision.precision import select_precision, validate_sensitive_operations


class TestPrecision(unittest.TestCase):
    def test_turing_gets_float16(self):
        policy = select_precision("bfloat16")
        # Without a GPU this resolves to the CPU policy; with one it must
        # never hand out bfloat16 for a card that cannot run it.
        if policy.capability is not None and policy.capability[0] < 8:
            self.assertEqual(policy.dtype_name, "float16")
            self.assertIn("float16", policy.reason.lower())

    def test_explicit_float16_is_honoured(self):
        policy = select_precision("float16")
        self.assertEqual(policy.dtype_name, "float16")

    def test_bfloat16_downgrades_on_old_hardware(self):
        policy = select_precision("bfloat16")
        if policy.capability is not None and not policy.supports_native_bf16:
            self.assertEqual(policy.dtype_name, "float16")
            self.assertTrue(policy.warnings)

    def test_numerical_validation_reports_a_verdict(self):
        policy = select_precision()
        report = validate_sensitive_operations(policy)
        self.assertIn("verdict", report)
        self.assertIn("checks", report)
        self.assertIn("safe", report)

    def test_numerical_validation_catches_an_overflow(self):
        import torch

        policy = select_precision("float16")
        # A latent of this size makes the flow target overflow FP16, whose
        # largest finite value is 65504.
        latents = torch.full((1, 4, 2, 2, 2), 100000.0)
        report = validate_sensitive_operations(policy, sample_latents=latents)
        self.assertFalse(report["safe"])
        self.assertIn("unsafe", report["verdict"])


class TestPresets(unittest.TestCase):
    def test_smoke_preset_is_the_low_memory_one(self):
        smoke = get_config("wan-1.3b-smoke")
        self.assertEqual(smoke.width, 416)
        self.assertEqual(smoke.height, 240)
        self.assertEqual(smoke.num_frames, 17)
        self.assertEqual(smoke.num_inference_steps, 20)

    def test_portrait_preset_is_nine_by_sixteen(self):
        portrait = get_config("wan-1.3b-portrait")
        self.assertAlmostEqual(portrait.width / portrait.height, 9 / 16, places=2)

    def test_presets_use_hardware_aware_precision(self):
        for name, config in PRESETS.items():
            with self.subTest(preset=name):
                self.assertEqual(config.dtype, "auto")


class TestPreflight(unittest.TestCase):
    def test_report_has_the_required_checks(self):
        from honey_vision.preflight import run_preflight

        report = run_preflight("wan-1.3b-smoke")
        names = {check.name for check in report.checks}
        for expected in ("gpu", "precision", "system_ram", "disk", "dependencies"):
            self.assertIn(expected, names)

    def test_report_serialises(self):
        from honey_vision.preflight import run_preflight

        report = run_preflight("wan-1.3b-smoke")
        payload = report.as_dict()
        self.assertIn("ok", payload)
        json.dumps(payload)


class TestDownloadPlan(unittest.TestCase):
    def test_duplicate_precisions_are_collapsed(self):
        files = [
            "model_index.json",
            "tokenizer.json",
            "vocab.txt",
            "transformer/diffusion_pytorch_model.fp16.safetensors",
            "transformer/diffusion_pytorch_model.safetensors",
            "transformer/diffusion_pytorch_model.bin",
        ]
        plan = plan_download(files, prefer="fp16")

        self.assertIn("model_index.json", plan.keep)
        self.assertIn("transformer/diffusion_pytorch_model.fp16.safetensors", plan.keep)
        self.assertNotIn("transformer/diffusion_pytorch_model.safetensors", plan.keep)
        self.assertNotIn("transformer/diffusion_pytorch_model.bin", plan.keep)

    def test_alternative_formats_are_skipped(self):
        files = ["model.safetensors", "model.bin", "model.pth", "model.onnx", "notes.md"]
        plan = plan_download(files)

        self.assertEqual(plan.keep, ["model.safetensors"])
        self.assertIn("model.bin", plan.ignore)
        self.assertIn("model.onnx", plan.ignore)

    def test_no_weight_is_lost(self):
        files = ["a.safetensors", "b.safetensors", "c.fp16.safetensors"]
        plan = plan_download(files)
        for name in ("a.safetensors", "b.safetensors"):
            self.assertIn(name, plan.keep)


class TestRecoveryLadder(unittest.TestCase):
    def test_ladder_starts_with_the_cheapest_loss(self):
        config = get_config("wan-1.3b-t2v")
        ladder = recovery_ladder(config)
        self.assertTrue(ladder)
        self.assertEqual(ladder[0]["name"], "fewer-steps")

    def test_ladder_ends_with_quantisation_and_offload(self):
        config = get_config("wan-1.3b-t2v")
        ladder = recovery_ladder(config)
        names = [rung["name"] for rung in ladder]
        self.assertIn("int8-quantization", names)
        self.assertIn("sequential-offload", names)
        # The expensive fallbacks come last.
        self.assertLess(names.index("fewer-frames"), names.index("int8-quantization"))

    def test_frames_stay_valid_for_the_model(self):
        config = get_config("wan-1.3b-t2v")
        for rung in recovery_ladder(config):
            if "num_frames" in rung:
                self.assertEqual((rung["num_frames"] - 1) % 4, 0)

    def test_resolution_falls_back_in_multiples_of_sixteen(self):
        config = get_config("wan-1.3b-t2v")
        for rung in recovery_ladder(config):
            if "width" in rung:
                self.assertEqual(rung["width"] % 16, 0)
                self.assertEqual(rung["height"] % 16, 0)
                self.assertLess(rung["width"], config.width)

    def test_applying_a_rung_changes_the_config(self):
        config = get_config("wan-1.3b-t2v")
        reduced = apply_recovery(config, {"name": "fewer-frames", "num_frames": 17})
        self.assertEqual(reduced.num_frames, 17)
        self.assertEqual(config.num_frames, 49)


class TestSaveResult(unittest.TestCase):
    def test_video_and_report_are_written_together(self):
        from honey.media import write_video  # noqa: F401 - imported for the encoder

        frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
        report = ResourceReport(seconds=1.5, peak_vram_gb=8.25, frames=4, resolution=(32, 32))

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "clip.mp4"
            video_path, report_path = save_result(target, frames, report, fps=12)

            self.assertTrue(video_path.exists())
            self.assertTrue(report_path.exists())
            payload = json.loads(report_path.read_text())
            self.assertEqual(payload["peak_vram_gb"], 8.25)
            self.assertEqual(payload["frames"], 4)


class TestBenchmark(unittest.TestCase):
    def test_suites_exist(self):
        self.assertEqual(PROMPT_SUITES["standard"], STANDARD_PROMPTS)
        self.assertEqual(PROMPT_SUITES["portrait"], PORTRAIT_PROMPTS)
        self.assertEqual(PROMPT_SUITES["last_signal"], LAST_SIGNAL_PROMPTS)

    def test_suites_are_not_empty_and_are_distinct(self):
        for name, prompts in PROMPT_SUITES.items():
            with self.subTest(suite=name):
                self.assertGreaterEqual(len(prompts), 5)
        self.assertNotEqual(STANDARD_PROMPTS, PORTRAIT_PROMPTS)
        self.assertNotEqual(PORTRAIT_PROMPTS, LAST_SIGNAL_PROMPTS)

    def test_last_signal_prompts_are_cinematic(self):
        for prompt in LAST_SIGNAL_PROMPTS:
            self.assertGreater(len(prompt), 30)

    def test_comparison_is_paired_on_prompt_and_seed(self):
        baseline = {
            "seeds": [0],
            "quality": {"mean_clip_score": 0.2, "retrieval_accuracy": "1/2"},
            "clips": [
                {"prompt": "a", "seed": 0, "metrics": {"clip_score": 0.2, "temporal_consistency": 0.9},
                 "resources": {"peak_vram_gb": 8.0}},
                {"prompt": "b", "seed": 0, "metrics": {"clip_score": 0.3, "temporal_consistency": 0.8},
                 "resources": {"peak_vram_gb": 8.0}},
            ],
        }
        tuned = {
            "seeds": [0],
            "quality": {"mean_clip_score": 0.25, "retrieval_accuracy": "2/2"},
            "clips": [
                {"prompt": "a", "seed": 0, "metrics": {"clip_score": 0.25, "temporal_consistency": 0.95},
                 "resources": {"peak_vram_gb": 9.0}},
                {"prompt": "b", "seed": 0, "metrics": {"clip_score": 0.3, "temporal_consistency": 0.85},
                 "resources": {"peak_vram_gb": 9.0}},
            ],
        }
        result = compare(baseline, tuned)

        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["mean_clip_score_delta"], 0.025, places=6)
        self.assertEqual(result["baseline_retrieval"], "1/2")
        self.assertEqual(result["tuned_retrieval"], "2/2")

    def test_comparison_refuses_disjoint_runs(self):
        baseline = {"seeds": [0], "quality": {}, "clips": [
            {"prompt": "a", "seed": 0, "metrics": {}, "resources": {}}]}
        tuned = {"seeds": [0], "quality": {}, "clips": [
            {"prompt": "z", "seed": 0, "metrics": {}, "resources": {}}]}
        with self.assertRaises(ValueError):
            compare(baseline, tuned)

    def test_baseline_validation_rejects_an_empty_run(self):
        with self.assertRaises(RuntimeError):
            validate_baseline({"clips": [], "quality": {}})

    def test_baseline_validation_rejects_missing_files(self):
        report = {
            "clips": [{"path": "/nonexistent/clip.mp4", "resources": {"frames": 10}}],
            "quality": {"mean_clip_score": 0.2, "retrieval_accuracy": "1/1"},
        }
        with self.assertRaises(RuntimeError):
            validate_baseline(report)


class TestApiContract(unittest.TestCase):
    def test_a_minimal_request_is_valid(self):
        request = validate(VideoRequest(prompt="a lighthouse at night"))
        self.assertEqual(request.prompt, "a lighthouse at night")

    def test_an_empty_prompt_is_rejected(self):
        with self.assertRaises(RequestError):
            validate(VideoRequest(prompt="   "))

    def test_dimensions_must_be_multiples_of_sixteen(self):
        with self.assertRaises(RequestError):
            validate(VideoRequest(prompt="x", width=415))

    def test_out_of_range_values_are_rejected(self):
        with self.assertRaises(RequestError):
            validate(VideoRequest(prompt="x", steps=LIMITS["steps_max"] + 1))
        with self.assertRaises(RequestError):
            validate(VideoRequest(prompt="x", guidance=LIMITS["guidance_max"] + 1))
        with self.assertRaises(RequestError):
            validate(VideoRequest(prompt="x", num_frames=LIMITS["frames_max"] + 1))

    def test_the_error_carries_the_field_name(self):
        with self.assertRaises(RequestError) as caught:
            validate(VideoRequest(prompt="x", width=415))
        self.assertEqual(caught.exception.field_name, "width")
        self.assertIn("error", caught.exception.as_dict())

    def test_the_response_always_carries_the_attribution(self):
        from honey_vision.api import VideoResponse

        response = VideoResponse(request_id="abc", status="completed")
        self.assertIn("Wan2.1", response.attribution)
        self.assertIn("Apache-2.0", response.attribution)
        json.dumps(response.as_dict())


if __name__ == "__main__":
    unittest.main()
