"""Recovering from a truncated model download.

A download that runs out of disk leaves a partial `.safetensors`, and the
loader reports it as a header that is too large. These tests pin the detection
and the cache-clearing that turns that into a retry instead of a dead end.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from honey_vision import pipeline


class TestCorruptDetection(unittest.TestCase):
    def test_the_truncated_header_message_is_corrupt(self):
        self.assertTrue(
            pipeline._is_corrupt_weights(
                RuntimeError("Error while deserializing header: header too large")
            )
        )

    def test_an_unrelated_error_is_not_corrupt(self):
        self.assertFalse(pipeline._is_corrupt_weights(RuntimeError("connection reset")))
        self.assertFalse(pipeline._is_corrupt_weights(RuntimeError("no such files")))


class TestClearCachedRepo(unittest.TestCase):
    def test_removes_the_snapshot_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["HF_HOME"] = tmp
            # huggingface_hub reads HF_HUB_CACHE at import; point it at our tmp.
            import huggingface_hub.constants as constants

            original = constants.HF_HUB_CACHE
            constants.HF_HUB_CACHE = str(Path(tmp) / "hub")
            try:
                target = Path(constants.HF_HUB_CACHE) / "models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers"
                target.mkdir(parents=True)
                (target / "blob").write_bytes(b"partial")

                removed = pipeline._clear_cached_repo("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")

                self.assertEqual(removed, str(target))
                self.assertFalse(target.exists())
            finally:
                constants.HF_HUB_CACHE = original

    def test_a_missing_snapshot_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            import huggingface_hub.constants as constants

            original = constants.HF_HUB_CACHE
            constants.HF_HUB_CACHE = str(Path(tmp) / "hub")
            try:
                self.assertIsNone(pipeline._clear_cached_repo("Nobody/Nothing"))
            finally:
                constants.HF_HUB_CACHE = original


class _FakePipeline:
    """Records how many times from_pretrained was called and can fail first."""

    calls = 0
    fail_first = False

    @classmethod
    def from_pretrained(cls, repo_id, **kwargs):
        cls.calls += 1
        if cls.fail_first and cls.calls == 1:
            raise RuntimeError("Error while deserializing header: header too large")
        return "pipe"


class TestLoadPipeline(unittest.TestCase):
    def setUp(self):
        _FakePipeline.calls = 0
        _FakePipeline.fail_first = False

    def test_variant_is_tried_before_plain(self):
        class Recorder(_FakePipeline):
            seen: list = []

            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                cls.seen.append(kwargs.get("variant"))
                if kwargs.get("variant") is None:
                    return "pipe"
                raise RuntimeError("no fp16 files")

        result = pipeline._load_pipeline(Recorder, _Config(), {"torch_dtype": "x"})
        self.assertEqual(result, "pipe")
        self.assertEqual(Recorder.seen, ["fp16", None])

    def test_a_persistent_failure_raises_with_both_attempts(self):
        class AlwaysFail(_FakePipeline):
            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError) as caught:
            pipeline._load_pipeline(AlwaysFail, _Config(), {})
        self.assertIn("variant: boom", str(caught.exception))
        self.assertIn("plain: boom", str(caught.exception))


class _Config:
    repo_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

    class facts:
        pipeline_class = "WanPipeline"


if __name__ == "__main__":
    unittest.main()
