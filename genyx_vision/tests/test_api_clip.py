"""The clip the server writes must contain the picture the sampler made.

This is the whole path in one test: a fake sampler hands back floats in
0..1, the server grades them, writes an MP4, and the file is read back. A
black clip is the failure mode that hides best — it has the right length,
the right size and no error, so it is checked here at the file level.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import genyx.media  # imported before the test changes directory
from genyx_vision import api, pipeline


class _FakeOutput:
    def __init__(self, frames):
        self.frames = [frames]


class _FakePipeline:
    """A sampler that returns a bright picture as floats in 0..1."""

    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        frames = np.zeros((9, 64, 64, 3), dtype=np.float32)
        frames[:, 16:48, 16:48, :] = 0.8
        return _FakeOutput(frames)


def _read_pixels(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    return np.asarray(frames, dtype=np.float32)


class TestTheWrittenClip(unittest.TestCase):
    def test_a_generated_clip_is_not_black(self):
        fake = _FakePipeline()
        original = pipeline.get_pipeline
        pipeline.get_pipeline = lambda *args, **kwargs: fake
        self.addCleanup(setattr, pipeline, "get_pipeline", original)

        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                request = api.VideoRequest(
                    prompt="a person playing guitar by a window",
                    width=64,
                    height=64,
                    num_frames=9,
                    seed=0,
                    quality="standard",
                    measure=False,
                    enhance_prompt=False,
                )
                response = api.run(request, device="cpu")
                self.assertEqual(response.status, "completed", response.error)
                self.assertTrue(response.video_path)
                pixels = _read_pixels(Path(response.video_path))
            finally:
                os.chdir(previous)

        self.assertGreater(float(pixels.max()), 100)
        self.assertGreater(float(pixels.mean()), 10)


if __name__ == "__main__":
    unittest.main()
