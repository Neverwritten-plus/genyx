"""Tests for the long-clip planner, the stitcher and the continuity report."""

from __future__ import annotations

import unittest

import numpy as np

from genyx.longform import continuity_report, plan_segments, stitch_segments


class PlanTests(unittest.TestCase):
    def test_a_short_shot_is_one_segment(self):
        plan = plan_segments(32, 32)
        self.assertEqual(plan.segment_count, 1)
        self.assertEqual(plan.seam_indices, ())
        self.assertEqual(plan.total_frames, 32)

    def test_a_long_shot_is_cut(self):
        plan = plan_segments(128, 32)
        self.assertEqual(plan.segment_count, 4)
        self.assertEqual(plan.seam_indices, (32, 64, 96))

    def test_the_blend_cannot_eat_the_segment(self):
        plan = plan_segments(64, 32, blend_frames=100)
        self.assertLessEqual(plan.blend_frames, 32 // 4)

    def test_a_zero_blend_is_allowed(self):
        plan = plan_segments(64, 32, blend_frames=0)
        self.assertEqual(plan.blend_frames, 0)


class StitchTests(unittest.TestCase):
    def test_segments_are_joined_in_order(self):
        first = np.zeros((4, 2, 2, 3), dtype=np.uint8)
        second = np.full((4, 2, 2, 3), 255, dtype=np.uint8)
        joined = stitch_segments([first, second], blend_frames=0)
        self.assertEqual(joined.shape, (8, 2, 2, 3))
        self.assertEqual(int(joined[-1].mean()), 255)

    def test_a_blend_averages_the_overlap(self):
        first = np.zeros((4, 2, 2, 3), dtype=np.uint8)
        second = np.full((4, 2, 2, 3), 255, dtype=np.uint8)
        joined = stitch_segments([first, second], blend_frames=2)
        # The two blended frames replace two frames of the first segment,
        # so the total length loses one frame per seam.
        self.assertEqual(joined.shape, (6, 2, 2, 3))
        # The first blended frame is still the outgoing one, the second is
        # already the incoming one: the picture moves across the seam.
        self.assertEqual(int(joined[2].mean()), 0)
        self.assertEqual(int(joined[3].mean()), 255)

    def test_one_segment_is_returned_unchanged(self):
        only = np.ones((3, 2, 2, 3), dtype=np.uint8)
        joined = stitch_segments([only], blend_frames=2)
        self.assertTrue(np.array_equal(joined, only))

    def test_no_segments_is_an_error(self):
        with self.assertRaises(ValueError):
            stitch_segments([])


class ContinuityTests(unittest.TestCase):
    def _moving_clip(self, frames=20):
        """A clip that slides one pixel per frame: every step is the same."""

        out = np.zeros((frames, 4, 4, 3), dtype=np.uint8)
        for index in range(frames):
            out[index] = (index * 10) % 256
        return out

    def test_a_continuous_clip_reports_no_visible_seam(self):
        frames = self._moving_clip()
        report = continuity_report(frames, (10,))
        self.assertTrue(report["continuous"])
        self.assertLessEqual(report["worst_seam_ratio"], 2.0)

    def test_a_jump_at_the_seam_is_found(self):
        frames = self._moving_clip()
        # A hard cut: one frame much brighter than the one before it.
        frames[10] = 255
        report = continuity_report(frames, (10,))
        self.assertFalse(report["continuous"])
        self.assertGreater(report["worst_seam_ratio"], 2.0)

    def test_seams_outside_the_clip_are_ignored(self):
        frames = self._moving_clip()
        report = continuity_report(frames, (0, 999))
        self.assertEqual(report["seams"], [])

    def test_a_bad_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            continuity_report(np.zeros((4, 4, 3)), (1,))


if __name__ == "__main__":
    unittest.main()
