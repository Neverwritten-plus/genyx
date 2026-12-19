"""Frames must survive the trip from the sampler to the video file.

diffusers returns frames as floats in 0..1. Writing those straight into a
uint8 buffer rounds every pixel to zero, which produces a black clip that
looks exactly like a successful generation: the right number of frames, the
right size, no error. These tests pin the scaling that keeps the picture.
"""

from __future__ import annotations

import unittest

import numpy as np

from genyx_vision.pipeline import _extract_frames
from genyx_vision.refine import RefinePlan, refine_clip


class _Output:
    def __init__(self, frames):
        self.frames = frames


class TestExtractFrames(unittest.TestCase):
    def test_floats_between_zero_and_one_are_scaled(self):
        frames = np.array([[[[0.0, 0.5, 1.0]]]], dtype=np.float32)
        out = _extract_frames(_Output(frames))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.max(), 255)
        self.assertEqual(int(out[0, 0, 0, 1]), 127)

    def test_floats_that_are_already_zero_to_255_are_untouched(self):
        frames = np.array([[[[0.0, 100.0, 255.0]]]], dtype=np.float32)
        out = _extract_frames(_Output(frames))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0, 0, 1]), 100)

    def test_uint8_frames_pass_straight_through(self):
        frames = np.array([[[[0, 12, 255]]]], dtype=np.uint8)
        out = _extract_frames(_Output(frames))
        self.assertEqual(int(out[0, 0, 0, 1]), 12)

    def test_a_black_frame_stays_black(self):
        frames = np.zeros((1, 1, 1, 3), dtype=np.float32)
        out = _extract_frames(_Output(frames))
        self.assertEqual(int(out.max()), 0)

    def test_a_sampler_that_overflowed_is_an_error_not_a_black_clip(self):
        frames = np.zeros((1, 1, 1, 3), dtype=np.float32)
        frames[0, 0, 0, 0] = np.nan
        with self.assertRaises(RuntimeError):
            _extract_frames(_Output(frames))


class TestRefineKeepsThePicture(unittest.TestCase):
    def test_float_frames_in_zero_to_one_are_not_rounded_to_black(self):
        frames = np.full((3, 4, 4, 3), 0.6, dtype=np.float32)
        out = refine_clip(frames, RefinePlan(temporal=0.25, sharpen=0.3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out.max()), 100)

    def test_uint8_frames_are_kept(self):
        frames = np.full((3, 4, 4, 3), 120, dtype=np.uint8)
        out = refine_clip(frames, RefinePlan(temporal=0.25, sharpen=0.3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out.max()), 100)


if __name__ == "__main__":
    unittest.main()
