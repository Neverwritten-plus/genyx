"""The clip metrics have to mean what they say.

A metric that cannot tell a still image from a moving clip, or a flat
colour from a picture, is worse than no metric: it makes the training log
look healthy while the model is producing noise.
"""

from __future__ import annotations

import unittest

import numpy as np

from honey.metrics import frame_differences, temporal_consistency, visual_quality


def _clip(count: int = 8, size: int = 16, kind: str = "move") -> np.ndarray:
    frames = np.zeros((count, size, size, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for index in range(count):
        if kind == "still":
            frame = np.full((size, size, 3), 120, dtype=np.uint8)
        elif kind == "flat":
            frame = np.full((size, size, 3), 90, dtype=np.uint8)
        else:
            frame = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        frames[index] = frame
    if kind == "move":
        # A steady diagonal drift: every frame differs from the last by the
        # same amount, so the motion is consistent.
        ramp = np.tile(np.arange(size, dtype=np.uint8) * 7, (size, 1))
        for index in range(count):
            frames[index] = np.stack([np.roll(ramp, index, axis=1)] * 3, axis=-1)
    return frames


class FrameDifferenceTests(unittest.TestCase):
    def test_a_still_clip_has_no_differences(self):
        self.assertEqual(frame_differences(_clip(kind="still")).size, 7)
        self.assertTrue((frame_differences(_clip(kind="still")) == 0).all())

    def test_a_single_frame_has_no_differences(self):
        self.assertEqual(frame_differences(_clip(count=1)).size, 0)


class TemporalConsistencyTests(unittest.TestCase):
    def test_a_still_clip_does_not_move(self):
        report = temporal_consistency(_clip(kind="still"))
        self.assertEqual(report["motion"], 0.0)
        self.assertEqual(report["moving"], 0.0)

    def test_a_moving_clip_moves(self):
        report = temporal_consistency(_clip(kind="move"))
        self.assertGreater(report["motion"], 0.0)
        self.assertEqual(report["moving"], 1.0)

    def test_a_flickering_clip_has_a_higher_flicker_than_a_steady_one(self):
        steady = temporal_consistency(_clip(kind="move"))
        flickering = np.zeros((8, 16, 16, 3), dtype=np.uint8)
        rng = np.random.default_rng(1)
        for index in range(8):
            flickering[index] = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
        report = temporal_consistency(flickering)
        self.assertGreater(report["flicker"], steady["flicker"])

    def test_an_empty_clip_does_not_raise(self):
        report = temporal_consistency(np.zeros((0, 16, 16, 3), dtype=np.uint8))
        self.assertEqual(report["consistency"], 0.0)


class VisualQualityTests(unittest.TestCase):
    def test_a_flat_colour_has_no_sharpness_and_is_blank(self):
        report = visual_quality(_clip(kind="flat"))
        self.assertLess(report["sharpness"], 1e-6)
        self.assertEqual(report["blank"], 1.0)

    def test_a_detailed_clip_has_sharpness(self):
        report = visual_quality(_clip(kind="move"))
        self.assertGreater(report["sharpness"], 0.0)
        self.assertEqual(report["blank"], 0.0)

    def test_the_frames_are_read_in_either_layout(self):
        clip = _clip(kind="move")
        as_channels = clip.transpose(0, 3, 1, 2)  # (T, 3, H, W)
        self.assertEqual(
            visual_quality(as_channels)["sharpness"], visual_quality(clip)["sharpness"]
        )


if __name__ == "__main__":
    unittest.main()
