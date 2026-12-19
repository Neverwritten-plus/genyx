"""The validation split has to be a split of source-video groups.

The clips of one video are near-duplicates of each other, and the videos of
one UCF101 group are cut from the same long video, so they share a
background, a viewpoint and often the same actors. A split that cuts inside a
group lets the model meet validation footage it has already memorised, and
the metrics then measure memorisation instead of generalisation — which is
the whole reason the holdout exists.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from genyx.train_diffusion import group_key, holdout_split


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


def _samples(classes: int = 5, groups: int = 4, clips: int = 5):
    """The corpus UCF101 looks like: classes, groups of videos, clips each."""

    samples = []
    for group in range(groups):
        for clip in range(clips):
            for klass in range(classes):
                name = f"v_Action{klass}_g{group + 1:02d}_c{clip + 1:02d}.avi"
                samples.append((Path("/data") / f"Action{klass}" / name, "caption"))
    return samples


class TestGroupKey(unittest.TestCase):
    def test_the_group_number_is_read_from_the_filename(self):
        path = Path("/data/Basketball/v_Basketball_g07_c03.avi")
        self.assertEqual(group_key(path), "Basketball/g07")

    def test_the_class_is_part_of_the_key(self):
        # The same group number is reused across classes, so the class has to
        # be part of the key or the two classes would be split together.
        first = group_key(Path("/data/Basketball/v_Basketball_g07_c01.avi"))
        second = group_key(Path("/data/Archery/v_Archery_g07_c01.avi"))
        self.assertNotEqual(first, second)

    def test_a_name_without_a_group_falls_back_to_itself(self):
        path = Path("/data/Basketball/holiday.avi")
        self.assertTrue(group_key(path))


class TestHoldoutSplit(unittest.TestCase):
    def test_no_video_appears_in_both_halves(self):
        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)
        train_videos = {path for path, _ in training.samples}
        val_videos = {path for path, _ in validation.samples}
        self.assertTrue(train_videos)
        self.assertTrue(val_videos)
        self.assertEqual(train_videos & val_videos, set())

    def test_no_group_appears_in_both_halves(self):
        # The point of the split: not one video of a held-out group may stay
        # in the training set.
        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)
        train_groups = {group_key(path) for path, _ in training.samples}
        val_groups = {group_key(path) for path, _ in validation.samples}
        self.assertEqual(train_groups & val_groups, set())

    def test_every_sample_is_kept(self):
        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)
        self.assertEqual(
            len(training.samples) + len(validation.samples), len(dataset.samples)
        )

    def test_the_split_is_the_same_every_time(self):
        dataset = _FakeDataset(_samples())
        first = holdout_split(dataset, 0.25, seed=7)
        second = holdout_split(dataset, 0.25, seed=7)
        self.assertEqual(
            [p for p, _ in first[1].samples], [p for p, _ in second[1].samples]
        )

    def test_a_different_seed_holds_out_different_videos(self):
        dataset = _FakeDataset(_samples())
        first = holdout_split(dataset, 0.25, seed=1)[1]
        second = holdout_split(dataset, 0.25, seed=2)[1]
        self.assertNotEqual(
            [p for p, _ in first.samples], [p for p, _ in second.samples]
        )

    def test_no_holdout_keeps_the_dataset(self):
        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.0, seed=1)
        self.assertIsNone(validation)
        self.assertIs(training, dataset)

    def test_the_holdout_is_about_the_right_size(self):
        dataset = _FakeDataset(_samples(classes=10, groups=10, clips=5))
        _, validation = holdout_split(dataset, 0.1, seed=3)
        groups = {group_key(path) for path, _ in validation.samples}
        # A tenth of the groups, not a tenth of the videos: the split counts
        # groups so that every group stays whole.
        self.assertEqual(len(groups), 10)

    def test_the_holdout_keeps_the_settings_of_the_dataset(self):
        dataset = _FakeDataset(_samples())
        dataset.max_clips_per_video = 4
        training, validation = holdout_split(dataset, 0.25, seed=1)
        self.assertEqual(training.max_clips_per_video, 4)
        self.assertEqual(validation.max_clips_per_video, 4)

    def test_a_single_group_cannot_be_split(self):
        # One group only: splitting it would put two videos of the same
        # shooting setup on both sides, so there is nothing to hold out.
        dataset = _FakeDataset(
            [
                (Path(f"/data/Action/v_Action_g01_c{clip}.avi"), "caption")
                for clip in range(6)
            ]
        )
        training, validation = holdout_split(dataset, 0.25, seed=1)
        self.assertIsNone(validation)
        self.assertIs(training, dataset)


if __name__ == "__main__":
    unittest.main()
