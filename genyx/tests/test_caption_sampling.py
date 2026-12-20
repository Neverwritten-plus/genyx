"""Tests for how the caption-retrieval measurement picks its clips.

The retrieval test has to compare *actions*, not near-identical prompts, so
one clip of each action was picked — which is why the measurement rested on
ten clips for as long as it did. Taking several clips of each action widens
the measurement, but only if the candidate set stays one caption per action:
otherwise the chance level moves and the number stops meaning what it meant.
These tests pin that down.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import torch


class MultiClassDataset:
    """Two actions, three clips each."""

    def __init__(self):
        self.samples = []
        for action in ("Running", "Jumping"):
            for clip in range(3):
                path = Path(f"/tmp/v_{action}_g01_c{clip:02d}.avi")
                self.samples.append((path, f"a person is {action.lower()}"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        torch.manual_seed(index)
        return {
            "video": torch.randn(3, 4, 8, 8),
            "caption": self.samples[index][1],
        }


class PickDistinctTests(unittest.TestCase):
    def test_one_clip_per_action_is_the_default(self):
        from genyx.evaluate import pick_distinct

        picked = pick_distinct(MultiClassDataset(), 10)
        self.assertEqual(len(picked), 2)

    def test_several_clips_of_each_action_can_be_taken(self):
        from genyx.evaluate import pick_distinct

        picked = pick_distinct(MultiClassDataset(), 10, clips_per_class=3)
        self.assertEqual(len(picked), 6)

    def test_the_picked_clips_cover_both_actions(self):
        from genyx.evaluate import pick_distinct

        dataset = MultiClassDataset()
        picked = pick_distinct(dataset, 10, clips_per_class=3)
        actions = {dataset.samples[index][0].stem.split("_")[1] for index in picked}
        self.assertEqual(actions, {"Running", "Jumping"})


class RetrievalCandidateTests(unittest.TestCase):
    def _result(self, clips_per_class):
        from genyx.evaluate import caption_retrieval

        class FakeVAE:
            def encode(self, clip):
                base = clip[:, :1].expand(-1, 4, -1, -1, -1)
                return base * 0.5 + 2.0

        class FakeTextEncoder:
            def encode(self, captions):
                return torch.zeros(len(captions), 4, 8)

        class FakeUNet:
            def __call__(self, noisy, t, context=None):
                return torch.zeros_like(noisy)

        class FakeDiffusion:
            timesteps = 200

            def q_sample(self, latents, t, noise):
                alpha = 1.0 - (t.float() / self.timesteps)
                return alpha.view(-1, 1, 1, 1, 1) * latents + noise

        return caption_retrieval(
            FakeUNet(),
            FakeVAE(),
            FakeTextEncoder(),
            FakeDiffusion(),
            MultiClassDataset(),
            torch.device("cpu"),
            count=10,
            clips_per_class=clips_per_class,
            latent_stats=(
                torch.tensor([1.0, 1.0, 1.0, 1.0]),
                torch.tensor([0.5, 0.5, 0.5, 0.5]),
            ),
            per_item=True,
        )

    def test_the_candidate_set_stays_one_caption_per_action(self):
        result = self._result(3)
        self.assertEqual(result["candidates"], 2)
        self.assertAlmostEqual(result["chance"], 0.5)

    def test_more_clips_are_measured(self):
        result = self._result(3)
        self.assertEqual(result["clips"], 6)
        self.assertEqual(len({item["caption"] for item in result["items"]}), 2)


class CompareReportsTests(unittest.TestCase):
    def _report(self, accuracies, clips=None):
        clips = clips if clips is not None else list(range(len(accuracies)))
        return {
            "per_clip": [
                {"clip": clip, "trials": 15, "accuracy": accuracy}
                for clip, accuracy in zip(clips, accuracies)
            ]
        }

    def test_two_reports_are_compared_clip_by_clip(self):
        from genyx.caption_eval import compare_reports

        left = self._report([0.5, 0.6, 0.4])
        right = self._report([0.2, 0.3, 0.1])
        result = compare_reports(left, right, resamples=200)
        self.assertAlmostEqual(result["estimate"], 0.3)
        self.assertEqual(result["clips"], 3)

    def test_reports_on_different_clips_are_refused(self):
        from genyx.caption_eval import compare_reports

        left = self._report([0.5, 0.6], clips=[1, 2])
        right = self._report([0.2, 0.3], clips=[3, 4])
        with self.assertRaises(ValueError):
            compare_reports(left, right, resamples=200)


if __name__ == "__main__":
    unittest.main()
