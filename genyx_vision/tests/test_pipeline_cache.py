"""The pipeline cache and the guard against black clips.

Two pieces of the serving path are pinned here:

* the pipeline is built once per configuration and reused, so a second
  request does not read tens of gigabytes of weights back from the disk,
* frames that are not finite numbers are a failure, not a clip. A sampler
  that overflows in fp16 fills the frames with NaNs, which would otherwise
  be written out as a black video that looks like a successful result.
"""

from __future__ import annotations

import unittest

import numpy as np

from genyx_vision import pipeline
from genyx_vision.api import _frames_are_finite


class TestPipelineCache(unittest.TestCase):
    def setUp(self):
        self._cache = dict(pipeline._PIPELINES)
        pipeline._PIPELINES.clear()
        self._built = []
        self._attached = []
        self._original = pipeline.build_pipeline
        self._original_load = pipeline.load_lora_adapter

        def fake_build(config, device="cuda"):
            self._built.append((config, device))
            return f"pipe-{len(self._built)}"

        def fake_load(pipe, adapter):
            self._attached.append((pipe, adapter))
            return pipe

        pipeline.build_pipeline = fake_build
        pipeline.load_lora_adapter = fake_load
        self.addCleanup(self._restore)

    def _restore(self):
        pipeline.build_pipeline = self._original
        pipeline.load_lora_adapter = self._original_load
        pipeline._PIPELINES.clear()
        pipeline._PIPELINES.update(self._cache)

    def _config(self):
        class Config:
            repo_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
            task = "t2v"
            dtype = "auto"
            offload = "model"
            quantization = "none"

        return Config()

    def test_the_same_configuration_reuses_one_pipeline(self):
        first = pipeline.get_pipeline(self._config())
        second = pipeline.get_pipeline(self._config())
        self.assertIs(first, second)
        self.assertEqual(len(self._built), 1)

    def test_a_different_adapter_gets_its_own_pipeline(self):
        first = pipeline.get_pipeline(self._config())
        second = pipeline.get_pipeline(self._config(), adapter="/adapter-a")
        self.assertIsNot(first, second)
        self.assertEqual(len(self._built), 2)

    def test_the_adapter_is_attached_when_it_is_asked_for(self):
        pipeline.get_pipeline(self._config(), adapter="/adapter-a")

        self.assertEqual(len(self._attached), 1)
        self.assertEqual(self._attached[0][1], "/adapter-a")


class TestFiniteFrames(unittest.TestCase):
    def test_normal_frames_are_finite(self):
        self.assertTrue(_frames_are_finite(np.zeros((2, 4, 4, 3), dtype=np.float32)))

    def test_nan_frames_are_rejected(self):
        frames = np.zeros((2, 4, 4, 3), dtype=np.float32)
        frames[1, 0, 0, 0] = np.nan
        self.assertFalse(_frames_are_finite(frames))

    def test_infinite_frames_are_rejected(self):
        frames = np.zeros((2, 4, 4, 3), dtype=np.float32)
        frames[0, 2, 2, 1] = np.inf
        self.assertFalse(_frames_are_finite(frames))

    def test_an_empty_clip_is_not_a_failure(self):
        self.assertTrue(_frames_are_finite(np.zeros((0, 4, 4, 3), dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
