"""Tests for the Core checkpoint comparison.

The comparison is the evidence that a checkpoint is better than the one it
replaced, so the parts that could quietly lie are tested: the table, the
pair parsing and the side-by-side layout.
"""

from __future__ import annotations

import unittest

import numpy as np

from genyx.compare_checkpoints import (
    _resize_nearest,
    frames_to_uint8,
    markdown_table,
    parse_pairs,
    side_by_side,
)


class CompareCheckpointsTests(unittest.TestCase):
    def test_parse_pairs_needs_a_name(self):
        self.assertEqual(
            parse_pairs(["step9000=a.pt"], "--checkpoints"), [("step9000", "a.pt")]
        )
        with self.assertRaises(ValueError):
            parse_pairs(["a.pt"], "--checkpoints")

    def test_markdown_table_marks_missing_values(self):
        table = markdown_table(
            [
                {"name": "step60k", "clip_alignment": 0.25, "retrieval_top1": None},
                {"name": "untrained", "clip_alignment": None, "retrieval_top1": 0.1},
            ]
        )
        self.assertIn("| step60k | 0.2500 |", table)
        self.assertIn("—", table)

    def test_side_by_side_places_clips_next_to_each_other(self):
        small = np.zeros((4, 8, 8, 3), dtype="uint8")
        tall = np.zeros((4, 16, 16, 3), dtype="uint8")
        panel = side_by_side([small, tall])
        # Both clips are scaled to the shorter height, so the result is
        # (frames, 8, 8 + 8, 3).
        self.assertEqual(panel.shape, (4, 8, 16, 3))

    def test_resize_keeps_pixels(self):
        image = np.zeros((4, 4, 3), dtype="uint8")
        image[0, 0] = 255
        resized = _resize_nearest(image, (2, 2))
        self.assertEqual(resized.shape, (2, 2, 3))
        self.assertEqual(int(resized.max()), 255)

    def test_frames_to_uint8_converts_and_moves_channels(self):
        import torch

        frames = torch.full((3, 3, 4, 4), -1.0)
        array = frames_to_uint8(frames)
        self.assertEqual(array.shape, (3, 4, 4, 3))
        self.assertEqual(int(array.min()), 0)
        self.assertEqual(int(array.max()), 0)

    def test_build_eval_prompts_is_deterministic_and_spread(self):
        from genyx.eval_session import build_eval_prompts

        first = build_eval_prompts(16)
        second = build_eval_prompts(16)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 16)
        self.assertEqual(len(set(first)), 16)

    def test_build_eval_prompts_handles_nothing_asked_for(self):
        from genyx.eval_session import build_eval_prompts

        self.assertEqual(build_eval_prompts(0), ())


if __name__ == "__main__":
    unittest.main()
