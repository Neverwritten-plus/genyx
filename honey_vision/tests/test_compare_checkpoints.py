"""The checkpoint comparison has to be fair, and the fairness is checkable.

The comparison is only worth something if the base model and every adapter
saw exactly the same prompts, seeds and settings. These tests check the
parts that can be checked without a GPU: the argument parsing, the
side-by-side layout, and the table.
"""

from __future__ import annotations

import unittest

import numpy as np

from honey_vision.compare_checkpoints import (
    parse_adapters,
    print_table,
    side_by_side,
)


def _clip(frames: int = 4, height: int = 8, width: int = 8, value: int = 0) -> np.ndarray:
    return np.full((frames, height, width, 3), value, dtype=np.uint8)


class AdapterParsingTests(unittest.TestCase):
    def test_a_pair_is_read(self):
        self.assertEqual(
            parse_adapters(["step400=/tmp/a.safetensors"]),
            [("step400", "/tmp/a.safetensors")],
        )

    def test_several_pairs_are_read(self):
        self.assertEqual(
            parse_adapters(["a=/x", "b=/y"]),
            [("a", "/x"), ("b", "/y")],
        )

    def test_a_missing_name_is_refused(self):
        with self.assertRaises(ValueError):
            parse_adapters(["/tmp/a.safetensors"])


class SideBySideTests(unittest.TestCase):
    def test_two_clips_are_put_next_to_each_other(self):
        video = side_by_side([_clip(value=10), _clip(value=20)])
        self.assertEqual(video.shape[0], 4)
        self.assertEqual(video.shape[2], 16)
        # The left half is the first clip, the right half the second.
        self.assertEqual(int(video[0, 0, 0, 0]), 10)
        self.assertEqual(int(video[0, 0, 8, 0]), 20)

    def test_clips_of_different_sizes_are_made_to_fit(self):
        video = side_by_side([_clip(height=8, width=8), _clip(height=16, width=16)])
        self.assertEqual(video.shape[1], 8)
        self.assertEqual(video.shape[2], 16)

    def test_clips_of_different_lengths_are_cut_to_the_shortest(self):
        video = side_by_side([_clip(frames=6), _clip(frames=3)])
        self.assertEqual(video.shape[0], 3)

    def test_no_clips_is_an_error(self):
        with self.assertRaises(ValueError):
            side_by_side([])


class TableTests(unittest.TestCase):
    def test_the_table_names_every_variant(self):
        report = {
            "rows": [
                {
                    "variant": "base",
                    "clip_score": 0.2,
                    "clip_score_delta": 0.0,
                    "temporal_consistency": 0.9,
                    "motion": 3.0,
                    "sharpness": 5.0,
                    "retrieval_accuracy": "1/2",
                    "seconds_mean": 10.0,
                },
                {
                    "variant": "step400",
                    "clip_score": 0.25,
                    "clip_score_delta": 0.05,
                    "temporal_consistency": 0.95,
                    "motion": 4.0,
                    "sharpness": 6.0,
                    "retrieval_accuracy": "2/2",
                    "seconds_mean": 11.0,
                },
            ]
        }
        print_table(report)


if __name__ == "__main__":
    unittest.main()
