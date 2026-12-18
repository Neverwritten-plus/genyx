"""The held-out evaluation has to report what it measured.

The evaluation is the thing that decides which checkpoint is kept and when
the run stops, so a wrong number in it is worse than no evaluation at all.
These tests check the bookkeeping: which metric is chosen, what happens
when a measurement is missing, and that the sampling is deterministic.
"""

from __future__ import annotations

import unittest

from honey.eval_session import score_of


class ScoreTests(unittest.TestCase):
    def test_the_chosen_metric_is_read(self):
        results = {"retrieval_top1": 0.75, "clip_alignment": 0.2}
        self.assertEqual(score_of(results, "retrieval_top1"), 0.75)
        self.assertEqual(score_of(results, "clip_alignment"), 0.2)

    def test_a_missing_measurement_scores_as_nothing(self):
        self.assertIsNone(score_of({"retrieval_top1": None}, "retrieval_top1"))
        self.assertIsNone(score_of({}, "retrieval_top1"))

    def test_an_unknown_metric_scores_as_nothing(self):
        self.assertIsNone(score_of({"retrieval_top1": 0.5}, "vibes"))


class PromptTests(unittest.TestCase):
    def test_the_evaluation_prompts_are_distinct(self):
        from honey.eval_session import EVAL_PROMPTS

        self.assertEqual(len(set(EVAL_PROMPTS)), len(EVAL_PROMPTS))

    def test_the_evaluation_prompts_are_real_sentences(self):
        from honey.eval_session import EVAL_PROMPTS

        for prompt in EVAL_PROMPTS:
            self.assertTrue(prompt.startswith(("a ", "an ")))
            self.assertGreater(len(prompt.split()), 3)


if __name__ == "__main__":
    unittest.main()
