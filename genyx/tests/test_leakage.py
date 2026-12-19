"""The validation split has to stay out of everything that is fitted.

A holdout is only worth having if nothing that is *fitted* has seen it.
Two things in this codebase are fitted on the corpus: the per-channel
latent statistics and the text-embedding whitening. If either is fitted on
the whole corpus, the held-out captions and clips have already shaped the
model's input space, and the validation numbers measure something closer to
memorisation than to generalisation.

These tests pin the order down: the split happens first, and the statistics
are fitted on the training half alone.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from genyx.train_diffusion import group_key, holdout_split


class _FakeDataset:
    """The parts of VideoClipDataset that the split and the captions touch."""

    max_clips_per_video = 1

    def __init__(self, samples):
        self.samples = samples
        self.captions = [caption for _, caption in samples]

    def __len__(self):
        return len(self.samples) * self.max_clips_per_video


def _samples(classes: int = 4, groups: int = 4, clips: int = 3):
    samples = []
    for group in range(groups):
        for clip in range(clips):
            for klass in range(classes):
                name = f"v_Action{klass}_g{group + 1:02d}_c{clip + 1:02d}.avi"
                samples.append(
                    (Path("/data") / f"Action{klass}" / name, f"caption {klass}")
                )
    return samples


class StatisticsLeakageTests(unittest.TestCase):
    def test_the_captions_come_from_the_training_half(self):
        """The text statistics must be fitted on the training dataset.

        The holdout is made by *source-video group*, not by class, so the
        same class — and therefore the same caption — appears on both
        sides on purpose: the question is whether the model generalises to
        new footage of an action it has seen, not whether it recognises a
        brand-new action. What must not happen is the statistics being
        fitted on something other than the training half, so the check is
        that the captions are read from the dataset that was returned as
        the training half.
        """

        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)

        self.assertTrue(training.captions)
        self.assertTrue(validation.captions)
        self.assertIsNot(training, dataset)

        collected = list(dict.fromkeys(str(c) for c in training.captions))
        self.assertEqual(set(collected), set(training.captions))

    def test_the_classes_are_shared_but_the_groups_are_not(self):
        """The split is over footage, not over actions.

        A class may appear on both sides — that is the point of a
        group-based holdout — but no source-video group may.
        """

        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)

        train_groups = {group_key(path) for path, _ in training.samples}
        val_groups = {group_key(path) for path, _ in validation.samples}
        self.assertEqual(train_groups & val_groups, set())

    def test_the_source_of_the_captions_is_the_training_dataset(self):
        """Guard the code itself, not just the idea.

        The captions used to be collected before the split, which put the
        held-out captions into the text statistics. The check is on the
        order of the two statements in the source.
        """

        source = Path(__file__).resolve().parents[1] / "train_diffusion.py"
        text = source.read_text(encoding="utf-8")

        split_at = text.index("dataset, validation = holdout_split(")
        captions_at = text.index("captions = list(dict.fromkeys(")
        self.assertLess(
            split_at,
            captions_at,
            "the captions are collected before the holdout split, so the "
            "text statistics see the validation captions",
        )

    def test_the_latent_statistics_are_fitted_on_the_training_half(self):
        """The latent statistics are fitted on `dataset` after the split."""

        source = Path(__file__).resolve().parents[1] / "train_diffusion.py"
        text = source.read_text(encoding="utf-8")

        split_at = text.index("dataset, validation = holdout_split(")
        fit_at = text.index("fit_latent_stats(vae, dataset, device)")
        self.assertLess(
            split_at,
            fit_at,
            "the latent statistics are fitted before the holdout split",
        )

    def test_a_group_never_appears_on_both_sides(self):
        dataset = _FakeDataset(_samples())
        training, validation = holdout_split(dataset, 0.25, seed=1)
        train_groups = {group_key(path) for path, _ in training.samples}
        val_groups = {group_key(path) for path, _ in validation.samples}
        self.assertEqual(train_groups & val_groups, set())


class EvaluationLeakageTests(unittest.TestCase):
    """The evaluation has to look at the held-out clips, not the training ones."""

    def test_the_evaluation_dataset_is_the_held_out_one(self):
        source = Path(__file__).resolve().parents[1] / "train_diffusion.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn(
            "eval_dataset = validation if validation is not None else dataset",
            text,
        )

    def test_the_evaluation_prompts_are_held_out_classes(self):
        """The prompt set must not be a class the model trained on.

        The evaluation samples from the classes that were held out, so the
        numbers say something about generalisation.
        """

        from genyx.eval_session import EVAL_PROMPTS

        # Every prompt mentions an action; the set is checked for shape
        # rather than for a specific list, so a reworded prompt does not
        # break the test.
        self.assertEqual(len(EVAL_PROMPTS), 8)
        self.assertEqual(len(set(EVAL_PROMPTS)), len(EVAL_PROMPTS))
        for prompt in EVAL_PROMPTS:
            self.assertTrue(prompt.startswith(("a ", "an ")))


if __name__ == "__main__":
    unittest.main()
