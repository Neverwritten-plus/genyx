"""Tests for the HONEY Vision engine.

Everything here runs on the CPU without a GPU and without downloading a
model: the registry, the presets, the LoRA target selection, the dataset
metadata round trip, the training objective maths and the quality metrics.
"""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from honey_vision.config import PRESETS, get_config
from honey_vision.evaluate import (
    motion_magnitude,
    score_clips,
    sharpness,
    temporal_consistency_from_pixels,
)
from honey_vision.finetune import learning_rate_at, prepare_inputs
from honey_vision.lora import target_modules_for
from honey_vision.registry import DEFAULT_MODEL, REGISTRY, describe, get_facts


class TestRegistry(unittest.TestCase):
    def test_default_model_is_registered(self):
        self.assertIn(DEFAULT_MODEL, REGISTRY)
        self.assertEqual(DEFAULT_MODEL, "wan-1.3b-t2v")

    def test_every_model_declares_its_licence(self):
        for key, facts in REGISTRY.items():
            with self.subTest(model=key):
                self.assertTrue(facts.license)
                self.assertTrue(facts.commercial_use)
                self.assertTrue(facts.sources)

    def test_licences_are_the_ones_we_selected_on(self):
        self.assertEqual(get_facts("wan-1.3b-t2v").license, "Apache-2.0")
        self.assertEqual(get_facts("cogvideox-2b").license, "Apache-2.0")
        # LTX is usable below a revenue threshold, but not unconditionally.
        ltx = get_facts("ltxv-2b")
        self.assertIn("10M", ltx.commercial_use)
        self.assertIn("paid Commercial Use Agreement", ltx.commercial_use)

    def test_zero_scope_is_marked_non_commercial(self):
        zeroscope = get_facts("zeroscope-v2")
        self.assertEqual(zeroscope.license, "CC-BY-NC-4.0")
        self.assertIn("Non-commercial", zeroscope.commercial_use)

    def test_describe_lists_every_model(self):
        table = describe()
        for facts in REGISTRY.values():
            self.assertIn(facts.name, table)

    def test_wan2_2_is_registered_with_its_real_licence(self):
        """Wan2.2 is Apache-2.0 across the family, and the 5B runs at 24 fps."""

        a14b = get_facts("wan2.2-t2v-a14b")
        self.assertEqual(a14b.license, "Apache-2.0")
        self.assertTrue(a14b.supports_t2v)
        self.assertIn("14B active", a14b.parameters)

        ti2v = get_facts("wan2.2-ti2v-5b")
        self.assertEqual(ti2v.license, "Apache-2.0")
        self.assertTrue(ti2v.supports_t2v)
        self.assertTrue(ti2v.supports_i2v)
        self.assertEqual(ti2v.native_fps, "24")

    def test_hunyuan_is_registered_with_its_territory_limit(self):
        """Its licence is not permissive, and the registry must say so."""

        hunyuan = get_facts("hunyuan-video")
        self.assertEqual(hunyuan.license, "Tencent Hunyuan Community License")
        self.assertIn("EU", hunyuan.commercial_use)
        self.assertIn("100M monthly active users", hunyuan.commercial_use)

    def test_every_new_entry_cites_a_source(self):
        """Nothing is recorded without somewhere to check it."""

        for key in ("wan2.2-t2v-a14b", "wan2.2-ti2v-5b", "hunyuan-video"):
            with self.subTest(model=key):
                self.assertTrue(REGISTRY[key].sources)
                for source in REGISTRY[key].sources:
                    self.assertTrue(source.startswith("https://"))


class TestPresets(unittest.TestCase):
    def test_presets_resolve(self):
        for name in PRESETS:
            config = get_config(name)
            self.assertTrue(config.repo_id.startswith(("Wan-AI/", "zai-org/", "Lightricks/")))

    def test_default_preset_is_the_wan_engine(self):
        config = get_config("wan-1.3b-t2v")
        self.assertEqual(config.model, "wan-1.3b-t2v")
        self.assertEqual(config.task, "t2v")
        self.assertEqual(config.pipeline_class if hasattr(config, "pipeline_class") else config.facts.pipeline_class, "WanPipeline")

    def test_frame_counts_are_valid_for_wan(self):
        # Wan expects a frame count of 4k+1.
        config = get_config("wan-1.3b-t2v")
        self.assertEqual((config.num_frames - 1) % 4, 0)

    def test_resolutions_are_multiples_of_16(self):
        for name, config in PRESETS.items():
            with self.subTest(preset=name):
                self.assertEqual(config.height % 16, 0)
                self.assertEqual(config.width % 16, 0)


class TestLoraTargets(unittest.TestCase):
    def test_wan_targets_include_attention_and_ffn(self):
        targets = target_modules_for("wan-1.3b-t2v")
        self.assertIn("to_q", targets)
        self.assertIn("to_v", targets)
        self.assertIn("ffn.net.0.proj", targets)

    def test_override_wins(self):
        targets = target_modules_for("wan-1.3b-t2v", ("only_this",))
        self.assertEqual(targets, ("only_this",))


class TestDatasetMetadata(unittest.TestCase):
    def test_write_and_read_round_trip(self):
        from honey_vision.dataset import read_metadata, write_metadata

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "playing_guitar").mkdir()
            (root / "playing_guitar" / "clip.mp4").write_bytes(b"not a real video")
            (root / "swimming").mkdir()
            (root / "swimming" / "clip.mp4").write_bytes(b"not a real video")

            metadata = write_metadata(root)
            rows = read_metadata(metadata)

            self.assertEqual(len(rows), 2)
            captions = sorted(caption for caption, _ in rows)
            self.assertEqual(captions, ["playing_guitar", "swimming"])

    def test_metadata_without_captions(self):
        from honey_vision.dataset import read_metadata, write_metadata

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "style").mkdir()
            (root / "style" / "clip.mp4").write_bytes(b"x")
            rows = read_metadata(write_metadata(root, caption_from_folder=False))
            self.assertEqual(rows, [("", "style/clip.mp4")])


class TestTrainingObjective(unittest.TestCase):
    def test_flow_matching_interpolates_between_data_and_noise(self):
        import torch

        latents = torch.zeros(1, 4, 2, 2, 2)
        noise = torch.ones_like(latents)
        steps = torch.tensor([0, 1000])

        x_t, target = prepare_inputs("flow", latents, noise, steps)

        self.assertTrue(torch.allclose(x_t[0], torch.zeros_like(x_t[0])))
        self.assertTrue(torch.allclose(x_t[1], torch.ones_like(x_t[1])))
        # The regression target is the direction of the flow.
        self.assertTrue(torch.allclose(target, noise - latents))

    def test_epsilon_prediction_scales_the_latent(self):
        import torch

        latents = torch.ones(1, 4, 2, 2, 2)
        noise = torch.zeros_like(latents)
        steps = torch.tensor([500])

        x_t, target = prepare_inputs("epsilon", latents, noise, steps)

        self.assertTrue(torch.allclose(target, noise))
        # The noisy input is the latent scaled by the schedule's alpha.
        self.assertTrue(bool((x_t < latents).all()))
        self.assertTrue(bool((x_t > 0).all()))

    def test_learning_rate_warms_up_then_decays(self):
        self.assertAlmostEqual(learning_rate_at(0, 1e-4, 10, 100), 1e-5)
        self.assertAlmostEqual(learning_rate_at(9, 1e-4, 10, 100), 1e-4)
        peak = learning_rate_at(10, 1e-4, 10, 100)
        self.assertAlmostEqual(peak, 1e-4)
        final = learning_rate_at(100, 1e-4, 10, 100)
        self.assertLess(final, peak * 0.01)


class TestQualityMetrics(unittest.TestCase):
    def test_motion_magnitude_detects_movement(self):
        static = np.full((4, 16, 16, 3), 100, dtype=np.uint8)
        moving = np.stack(
            [np.full((16, 16, 3), value, dtype=np.uint8) for value in (0, 60, 120, 180)]
        )
        self.assertEqual(motion_magnitude(static), 0.0)
        self.assertGreater(motion_magnitude(moving), 10.0)

    def test_sharpness_prefers_an_edge(self):
        flat = np.full((1, 16, 16, 3), 100, dtype=np.uint8)
        edge = np.zeros((1, 16, 16, 3), dtype=np.uint8)
        edge[:, :, 8:] = 255
        self.assertGreater(sharpness(edge), sharpness(flat))

    def test_temporal_consistency_of_a_static_clip_is_one(self):
        frames = np.full((5, 16, 16, 3), 80, dtype=np.uint8)
        self.assertAlmostEqual(temporal_consistency_from_pixels(frames), 1.0, places=3)

    def test_score_clips_produces_a_report(self):
        rng = np.random.default_rng(0)
        clips = [rng.integers(0, 255, (3, 32, 32, 3), dtype=np.uint8) for _ in range(2)]
        prompts = ["a cat on a table", "a car on a road"]

        clip_dir = Path("honey/models/clip-vit-base-patch32")
        if not clip_dir.exists():
            self.skipTest("the local CLIP weights are not available")

        report = score_clips(clips, prompts, clip_dir=str(clip_dir))

        self.assertEqual(report["clips"], 2)
        self.assertIn("mean_clip_score", report)
        self.assertEqual(report["chance_retrieval"], "1/2")
        correct, total = report["retrieval_accuracy"].split("/")
        self.assertEqual(int(total), 2)
        self.assertTrue(0 <= int(correct) <= 2)
        self.assertEqual(len(report["per_clip"]), 2)
        for entry in report["per_clip"]:
            self.assertIn("temporal_consistency", entry)
            self.assertIn("motion", entry)
            self.assertIn("sharpness", entry)


class TestRunnerStatus(unittest.TestCase):
    def test_status_reports_the_model_and_the_requirement(self):
        from honey_vision.runner import status

        result = status()

        self.assertIn("ready", result)
        self.assertIn("modelInstalled", result)
        self.assertIn("cuda", result)
        self.assertIn("note", result)
        self.assertEqual(result["defaultModel"], "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")


class TestImageToVideo(unittest.TestCase):
    """The path from a still frame to a clip that starts at that frame."""

    def test_a_data_url_is_accepted_as_the_starting_frame(self):
        from honey_vision.runner import load_image

        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (16, 12), (10, 120, 200)).save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")

        image = load_image(f"data:image/png;base64,{payload}")

        self.assertEqual(image.size, (16, 12))
        self.assertEqual(image.mode, "RGB")

    def test_a_file_path_is_accepted_as_the_starting_frame(self):
        from honey_vision.runner import load_image

        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "start.png"
            Image.new("RGB", (8, 8), (200, 10, 10)).save(path)

            image = load_image(str(path))

        self.assertEqual(image.size, (8, 8))

    def test_an_image_selects_the_image_to_video_foundation(self):
        """The text-to-video pipelines cannot take an image at all."""

        from honey_vision.config import PRESETS
        from honey_vision.runner import I2V_PRESET

        self.assertEqual(PRESETS[I2V_PRESET].task, "i2v")

    def test_the_image_to_video_foundation_is_registered(self):
        from honey_vision.registry import REGISTRY

        self.assertIn("wan-14b-i2v", REGISTRY)
        self.assertTrue(REGISTRY["wan-14b-i2v"].supports_i2v)


if __name__ == "__main__":
    unittest.main()
