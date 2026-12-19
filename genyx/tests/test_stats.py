"""The clustered statistics have to be right, or the numbers are decoration.

These tests pin down the behaviour that matters:

* a cluster bootstrap widens when the clusters disagree with each other,
  because that is exactly the situation the naive binomial gets wrong;
* the sign test counts clips, not trials, so a model that is right on every
  trial of every clip is separated from one that is right at chance;
* the paired bootstrap keeps the pairing, so it is narrower than the
  difference of two independent intervals on the same data.
"""

from __future__ import annotations

import random
import unittest

from genyx.stats import (
    clip_sign_test,
    cluster_bootstrap,
    one_sample_sign_flip_test,
    paired_cluster_bootstrap,
    sign_flip_test,
    summarise,
)


class TestClusterBootstrap(unittest.TestCase):
    def test_a_constant_gives_a_degenerate_interval(self):
        result = cluster_bootstrap([[1.0] * 5, [1.0] * 5, [1.0] * 5])
        self.assertAlmostEqual(result["estimate"], 1.0)
        self.assertAlmostEqual(result["low"], 1.0)
        self.assertAlmostEqual(result["high"], 1.0)

    def test_the_estimate_is_the_mean_of_all_observations(self):
        result = cluster_bootstrap([[1.0, 0.0], [1.0, 1.0]])
        self.assertAlmostEqual(result["estimate"], 0.75)

    def test_disagreeing_clusters_give_a_wider_interval(self):
        """The whole point of clustering.

        When some clips are always right and others are always wrong, the
        disagreement between clips is the real uncertainty. Pooling the
        trials hides it.
        """

        disagreeing = [[1.0] * 15 for _ in range(5)] + [[0.0] * 15 for _ in range(5)]
        agreeing = [[1.0] * 15 for _ in range(10)]
        wide = cluster_bootstrap(disagreeing, resamples=2000, seed=0)
        narrow = cluster_bootstrap(agreeing, resamples=2000, seed=0)
        self.assertGreater(
            wide["high"] - wide["low"],
            narrow["high"] - narrow["low"],
        )

    def test_an_empty_cluster_is_dropped(self):
        result = cluster_bootstrap([[], [1.0, 0.0]])
        self.assertEqual(result["clusters"], 1)
        self.assertEqual(result["observations"], 2)

    def test_no_clusters_is_an_error(self):
        with self.assertRaises(ValueError):
            cluster_bootstrap([])


class TestClipSignTest(unittest.TestCase):
    def test_a_model_at_chance_is_not_significant(self):
        rng = random.Random(7)
        clusters = [
            [1.0 if rng.random() < 0.1 else 0.0 for _ in range(15)] for _ in range(10)
        ]
        result = clip_sign_test(clusters, chance=0.1)
        self.assertFalse(result["significant"])
        self.assertGreater(result["p_value"], 0.05)

    def test_a_model_that_always_reads_the_caption_is_significant(self):
        clusters = [[1.0] * 15 for _ in range(10)]
        result = clip_sign_test(clusters, chance=0.1)
        self.assertTrue(result["significant"])
        self.assertLess(result["p_value"], 0.05)
        self.assertEqual(result["clips_above_chance"], 10)

    def test_the_test_counts_clips_not_trials(self):
        """One clip measured fifteen times is one observation.

        A model that is right on a single clip is not evidence of much,
        however many times that clip is measured.
        """

        clusters = [[1.0] * 15]
        result = clip_sign_test(clusters, chance=0.1)
        self.assertEqual(result["clusters"], 1)
        self.assertGreater(result["p_value"], 0.05)


class TestSignFlipTest(unittest.TestCase):
    def test_a_consistent_difference_is_significant(self):
        differences = [1.0] * 10
        result = sign_flip_test(differences, resamples=2000, seed=0)
        self.assertTrue(result["significant"])
        self.assertLess(result["p_value"], 0.05)

    def test_a_difference_that_cancels_is_not_significant(self):
        differences = [1.0, -1.0] * 5
        result = sign_flip_test(differences, resamples=2000, seed=0)
        self.assertFalse(result["significant"])

    def test_no_differences_is_an_error(self):
        with self.assertRaises(ValueError):
            sign_flip_test([])


class TestPairedClusterBootstrap(unittest.TestCase):
    def test_the_estimate_is_the_difference_of_the_cluster_means(self):
        first = [[1.0, 1.0], [1.0, 0.0]]
        second = [[0.0, 0.0], [0.0, 0.0]]
        result = paired_cluster_bootstrap(first, second, resamples=1000, seed=0)
        self.assertAlmostEqual(result["estimate"], 0.75)

    def test_a_consistent_difference_excludes_zero(self):
        first = [[1.0] * 10 for _ in range(10)]
        second = [[0.0] * 10 for _ in range(10)]
        result = paired_cluster_bootstrap(first, second, resamples=2000, seed=0)
        self.assertTrue(result["excludes_zero"])
        self.assertAlmostEqual(result["estimate"], 1.0)

    def test_the_pairing_is_kept(self):
        """Two models that agree on every clip cancel clip difficulty.

        The per-clip values vary a lot, but the pairing removes that
        variance, so the interval is tight.
        """

        first = [[1.0, 0.0] for _ in range(10)]
        second = [[1.0, 0.0] for _ in range(10)]
        result = paired_cluster_bootstrap(first, second, resamples=2000, seed=0)
        self.assertAlmostEqual(result["estimate"], 0.0)
        self.assertAlmostEqual(result["low"], 0.0)
        self.assertAlmostEqual(result["high"], 0.0)

    def test_mismatched_cluster_counts_are_an_error(self):
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap([[1.0]], [[1.0], [0.0]])


class TestOneSampleSignFlipTest(unittest.TestCase):
    def test_clips_above_the_centre_are_significant(self):
        result = one_sample_sign_flip_test([0.6] * 10, 0.1, resamples=2000, seed=0)
        self.assertTrue(result["significant"])
        self.assertLess(result["p_value"], 0.05)

    def test_clips_at_the_centre_are_not_significant(self):
        result = one_sample_sign_flip_test([0.1] * 10, 0.1, resamples=2000, seed=0)
        self.assertFalse(result["significant"])

    def test_the_number_of_units_is_the_number_of_clips(self):
        """One clip measured many times is still one unit of evidence."""

        result = one_sample_sign_flip_test([0.9], 0.1, resamples=2000, seed=0)
        self.assertEqual(result["clusters"], 1)
        self.assertGreater(result["p_value"], 0.05)

    def test_no_values_is_an_error(self):
        with self.assertRaises(ValueError):
            one_sample_sign_flip_test([], 0.1)


class TestSummarise(unittest.TestCase):
    def test_the_summary_carries_both_the_interval_and_the_test(self):
        clusters = [[1.0] * 15 for _ in range(10)]
        result = summarise(clusters, chance=0.1, resamples=1000, seed=0)
        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertTrue(result["above_chance"])
        self.assertTrue(result["significant"])
        self.assertEqual(result["clusters"], 10)
        self.assertEqual(result["observations"], 150)


if __name__ == "__main__":
    unittest.main()
