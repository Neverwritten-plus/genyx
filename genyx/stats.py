"""Confidence intervals for measurements that repeat on the same clips.

A caption-conditioning measurement is run many times on the same clip: once
per timestep, once per noise seed. The trials are *not* independent. A clip
the model happens to like is liked at every timestep and every seed, so
counting 150 trials as 150 observations makes the error bar far too narrow.
The honest unit of observation is the **clip**, and the trials on a clip are
repeated measurements of one thing.

This module provides the statistics that respect that structure:

* `cluster_bootstrap` resamples **clips**, not trials, and recomputes the
  statistic on each resample. The interval it returns is the interval a
  fresh set of clips would have produced.
* `paired_cluster_bootstrap` compares two models measured on the same clips,
  resampling clips and keeping the pairing intact. The pairing cancels the
  clip effect, which is where most of the variance lives.
* `sign_flip_test` is the exact randomisation test for a **paired**
  comparison: it flips the sign of the per-clip differences. It is valid no
  matter how the trials inside a clip are correlated, because the pairing
  has already removed the clip effect.
* `clip_sign_test` is the exact test for "better than chance": it counts the
  clips whose accuracy is above the chance level and uses the sign
  distribution. It assumes the per-clip accuracy is symmetric about the
  chance level under the null, which is the standard assumption for this
  kind of test and is stated rather than hidden.

Everything is deterministic given a seed, so a number in a report can be
reproduced exactly.

The statistics here are exact or asymptotic in the usual sense; they assume
the clips are exchangeable within a resample, which is what a group-disjoint
split buys.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Iterable, Sequence


def cluster_bootstrap(
    clusters: Sequence[Sequence[float]],
    statistic: Callable[[Sequence[float]], float] = lambda values: sum(values) / len(values),
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """A percentile interval for a statistic computed over clustered data.

    `clusters` is one sequence of observations per independent unit. Each
    resample draws as many units as there are clusters, with replacement,
    and concatenates their observations before computing the statistic.

    The returned interval is the percentile interval of the resampled
    statistics. When the clusters have equal size this is close to the
    interval for the mean of the cluster means; when they do not, the
    cluster-weighted mean is what the resampling reflects, which is the
    right thing for a measurement where some clips were measured more often
    than others.
    """

    clusters = [list(cluster) for cluster in clusters]
    clusters = [cluster for cluster in clusters if cluster]
    if not clusters:
        raise ValueError("cluster_bootstrap needs at least one non-empty cluster")
    if len(clusters) == 1:
        value = statistic(clusters[0])
        return {
            "estimate": float(value),
            "low": float(value),
            "high": float(value),
            "resamples": 0,
            "clusters": 1,
            "observations": len(clusters[0]),
        }

    rng = random.Random(seed)
    count = len(clusters)
    statistics: list[float] = []
    for _ in range(resamples):
        drawn = [clusters[rng.randrange(count)] for _ in range(count)]
        flat = [value for cluster in drawn for value in cluster]
        statistics.append(statistic(flat))

    statistics.sort()
    low = _percentile(statistics, alpha / 2.0)
    high = _percentile(statistics, 1.0 - alpha / 2.0)
    flat_all = [value for cluster in clusters for value in cluster]
    return {
        "estimate": float(statistic(flat_all)),
        "low": float(low),
        "high": float(high),
        "resamples": resamples,
        "clusters": count,
        "observations": len(flat_all),
    }


def paired_cluster_bootstrap(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """The interval for the difference between two measurements.

    The two measurements are taken on the same clips — the same footage, the
    same timesteps, the same seeds — so the comparison is paired. The
    resample keeps the pairing: a clip that is resampled is resampled in
    both measurements.

    A paired interval is narrower than the difference of two independent
    intervals, and it is the only one that is honest here, because the two
    models are scored on exactly the same clips.
    """

    if len(first) != len(second):
        raise ValueError("paired_cluster_bootstrap needs the same clusters")
    pairs = [
        ([float(a) for a in left], [float(b) for b in right])
        for left, right in zip(first, second)
    ]
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs:
        raise ValueError("paired_cluster_bootstrap needs at least one non-empty cluster")

    def difference(drawn: Sequence[tuple[list[float], list[float]]]) -> float:
        total = 0.0
        count = 0
        for left, right in drawn:
            total += sum(left) / len(left) - sum(right) / len(right)
            count += 1
        return total / max(count, 1)

    estimate = difference(pairs)
    rng = random.Random(seed)
    count = len(pairs)
    statistics: list[float] = []
    for _ in range(resamples):
        drawn = [pairs[rng.randrange(count)] for _ in range(count)]
        statistics.append(difference(drawn))
    statistics.sort()
    return {
        "estimate": float(estimate),
        "low": float(_percentile(statistics, alpha / 2.0)),
        "high": float(_percentile(statistics, 1.0 - alpha / 2.0)),
        "resamples": resamples,
        "clusters": count,
        "excludes_zero": bool(
            _percentile(statistics, alpha / 2.0) > 0.0
            or _percentile(statistics, 1.0 - alpha / 2.0) < 0.0
        ),
    }


def sign_flip_test(
    differences: Sequence[float],
    resamples: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """The exact randomisation test for a paired comparison.

    Under the null "the two models are the same", the sign of each clip's
    difference is equally likely either way. Flipping the signs at random
    therefore generates the null distribution.

    This test is valid no matter how the trials inside a clip are
    correlated, because the pairing has already removed the clip effect
    before the signs are flipped. It is the test to quote for a comparison
    between two checkpoints measured on the same footage.
    """

    values = [float(value) for value in differences]
    if not values:
        raise ValueError("sign_flip_test needs at least one difference")
    observed = sum(values) / len(values)
    rng = random.Random(seed)
    count = len(values)
    extreme = 0
    for _ in range(resamples):
        total = 0.0
        for value in values:
            total += value if rng.random() < 0.5 else -value
        statistic = total / count
        if abs(statistic) >= abs(observed) - 1e-12:
            extreme += 1
    p_value = (extreme + 1) / (resamples + 1)
    return {
        "observed": float(observed),
        "p_value": float(p_value),
        "clusters": count,
        "resamples": resamples,
        "significant": bool(p_value < 0.05),
    }


def clip_sign_test(
    clusters: Sequence[Sequence[float]],
    chance: float,
) -> dict[str, float]:
    """The exact test for "better than chance", counted over clips.

    Each clip contributes one observation: its accuracy over all of its
    trials. Under the null the accuracy is centred on the chance level, so
    the number of clips above chance follows a binomial distribution with
    p = 0.5 (ties count half). The test therefore has as many units of
    evidence as there are clips, not as many as there are trials.

    The assumption — that the per-clip accuracy is symmetric about the
    chance level under the null — is the standard assumption for a sign
    test and is stated rather than hidden.
    """

    clusters = [list(cluster) for cluster in clusters if cluster]
    if not clusters:
        raise ValueError("clip_sign_test needs at least one cluster")
    means = [sum(cluster) / len(cluster) for cluster in clusters]
    above = sum(1.0 for mean in means if mean > chance)
    below = sum(1.0 for mean in means if mean < chance)
    ties = len(means) - above - below
    effective = above + 0.5 * ties
    total = len(means)

    # A two-sided exact binomial test with p = 0.5, taken in the direction of
    # the observation: if most clips are above chance the evidence is the
    # upper tail, and vice versa. Doubling the smaller directional tail
    # would make a model that is right on every clip look like no evidence
    # at all, because the lower tail is then the whole distribution.
    lower_tail = sum(
        math.comb(total, k) * (0.5**total) for k in range(0, int(math.floor(effective)) + 1)
    )
    upper_tail = sum(
        math.comb(total, k) * (0.5**total) for k in range(int(math.ceil(effective)), total + 1)
    )
    if above >= below:
        p_value = min(1.0, 2.0 * upper_tail)
    else:
        p_value = min(1.0, 2.0 * lower_tail)

    return {
        "observed": float(sum(means) / len(means)),
        "chance": float(chance),
        "clips_above_chance": int(above),
        "clips_below_chance": int(below),
        "clips_tied": int(ties),
        "p_value": float(p_value),
        "clusters": total,
        "significant": bool(p_value < 0.05),
    }


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """A linear-interpolation percentile of an already sorted sequence."""

    if not sorted_values:
        raise ValueError("no values")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[int(position)])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    )


def one_sample_sign_flip_test(
    values: Sequence[float],
    centre: float,
    resamples: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """The randomisation test for "the clips are centred on `centre`".

    Each clip contributes one number: its accuracy over all of its trials.
    The deviation of that number from the centre is what the test works on,
    so the repeated trials inside a clip never enter the test as separate
    observations.

    Under the null the deviations are symmetric about zero, so flipping their
    signs at random generates the null distribution. The observed statistic
    is the mean deviation; the p-value is how often the randomisation
    produces something at least as extreme.

    The symmetry assumption is the same one the sign test makes, and it is
    stated rather than hidden: it says the model cannot be *systematically*
    worse than chance on some clips and better on others without the
    distribution of deviations being lopsided.
    """

    deviations = [float(value) - float(centre) for value in values]
    if not deviations:
        raise ValueError("one_sample_sign_flip_test needs at least one value")
    observed = sum(deviations) / len(deviations)
    rng = random.Random(seed)
    count = len(deviations)
    extreme = 0
    for _ in range(resamples):
        total = 0.0
        for deviation in deviations:
            total += deviation if rng.random() < 0.5 else -deviation
        statistic = total / count
        if abs(statistic) >= abs(observed) - 1e-12:
            extreme += 1
    p_value = (extreme + 1) / (resamples + 1)
    return {
        "observed": float(observed),
        "centre": float(centre),
        "p_value": float(p_value),
        "clusters": count,
        "resamples": resamples,
        "significant": bool(p_value < 0.05),
    }


def summarise(
    clusters: Iterable[Sequence[float]],
    chance: float,
    resamples: int = 10000,
    seed: int = 0,
) -> dict[str, object]:
    """The full picture for one measurement: interval and test together."""

    clusters = [list(cluster) for cluster in clusters if cluster]
    interval = cluster_bootstrap(clusters, resamples=resamples, seed=seed)
    test = clip_sign_test(clusters, chance)
    means = [sum(cluster) / len(cluster) for cluster in clusters]
    location = one_sample_sign_flip_test(
        means, chance, resamples=resamples, seed=seed
    )
    return {
        "accuracy": interval["estimate"],
        "ci_low": interval["low"],
        "ci_high": interval["high"],
        "ci_level": 0.95,
        "chance": chance,
        "above_chance": bool(interval["low"] > chance),
        "clusters": interval["clusters"],
        "observations": interval["observations"],
        "p_value": location["p_value"],
        "test": "one-sample sign-flip over clip accuracies",
        "sign_test_p_value": test["p_value"],
        "clips_above_chance": test["clips_above_chance"],
        "clips_below_chance": test["clips_below_chance"],
        "clips_tied": test["clips_tied"],
        "significant": location["significant"],
        "resamples": interval["resamples"],
    }
