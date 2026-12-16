"""The validation split has to be a split of videos, not of clips.

The clips of one video are near-duplicates of each other. A split that cuts
between them lets the model meet a validation clip it has already memorised,
and the metrics then measure memorisation instead of generalisation — which
is the whole reason the holdout exists.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from honey.train_diffusion import holdout_split


class _FakeDataset:
    """The parts of VideoClipDataset that the split touches.

    A real dataset holds one entry per video; the extra clips of a video are
    produced when it is indexed.
    """

    max_clips_per_video = 1

    def __init__(self, samples):
        self.samples = samples
        self.captions = [caption for _, caption in samples]

    def __len__(self):
        return len(self.samples) * self.max_clips_per_video


def _samples(videos: int):
    return [
        (Path(f"/data/class{video % 5}/v_{video}_g01_c01.avi"), f"caption {video}")
        for video in range(videos)
    ]


class TestHoldoutSplit(unittest.TestCase):
    def test_no_video_appears_in_both_halves(self):
        dataset = _FakeDataset(_samples(40))
        training, validation = holdout_split(dataset, 0.25, seed=1)
        train_videos = {path for path, _ in training.samples}
        val_videos = {path for path, _ in validation.samples}
        self.assertTrue(train_videos)
        self.assertTrue(val_videos)
        self.assertEqual(train_videos & val_videos, set())

    def test_every_sample_is_kept(self):
        dataset = _FakeDataset(_samples(40))
        training, validation = holdout_split(dataset, 0.25, seed=1)
        self.assertEqual(
            len(training.samples) + len(validation.samples), len(dataset.samples)
        )

    def test_the_split_is_the_same_every_time(self):
        dataset = _FakeDataset(_samples(40))
        first = holdout_split(dataset, 0.25, seed=7)
        second = holdout_split(dataset, 0.25, seed=7)
        self.assertEqual(
            [p for p, _ in first[1].samples], [p for p, _ in second[1].samples]
        )

    def test_a_different_seed_holds_out_different_videos(self):
        dataset = _FakeDataset(_samples(40))
        first = holdout_split(dataset, 0.25, seed=1)[1]
        second = holdout_split(dataset, 0.25, seed=2)[1]
        self.assertNotEqual(
            [p for p, _ in first.samples], [p for p, _ in second.samples]
        )

    def test_no_holdout_keeps_the_dataset(self):
        dataset = _FakeDataset(_samples(10))
        training, validation = holdout_split(dataset, 0.0, seed=1)
        self.assertIsNone(validation)
        self.assertIs(training, dataset)

    def test_the_holdout_is_about_the_right_size(self):
        dataset = _FakeDataset(_samples(100))
        _, validation = holdout_split(dataset, 0.1, seed=3)
        videos = {path for path, _ in validation.samples}
        self.assertEqual(len(videos), 10)

    def test_the_holdout_keeps_the_settings_of_the_dataset(self):
        dataset = _FakeDataset(_samples(40))
        dataset.max_clips_per_video = 4
        training, validation = holdout_split(dataset, 0.25, seed=1)
        self.assertEqual(training.max_clips_per_video, 4)
        self.assertEqual(validation.max_clips_per_video, 4)


if __name__ == "__main__":
    unittest.main()
