"""Is a difference between two search systems real, or could it be luck of the query sample?

Used by results.py. Nothing here knows about search: it works on one number per query
(nDCG@10) for two systems that were run on the SAME queries.

Why this is needed: 300 test queries is a small sample. If hybrid scores 0.740 and dense
scores 0.720, a different set of 300 questions might give 0.730 vs 0.735. Two tools say how
much to trust the gap:

  bootstrap_ci   A 95% confidence interval. Re-draw 300 queries WITH replacement from the 300
                 we have, 10,000 times, and compute the average each time. The middle 95% of
                 those averages is the interval. If the interval for "hybrid minus dense"
                 stays above 0, the gain is unlikely to be a sampling accident.

  sign_flip_p    A p-value from a paired randomisation test. Assume there is NO real
                 difference: then for each query the sign of (hybrid - dense) is a coin flip.
                 Flip every sign at random 10,000 times and count how often the average gap
                 is as large as the one we saw. Few such cases = small p = hard to explain
                 by luck. (Two-sided: it counts big gaps in either direction.)

Why paired: both systems answer the same questions, and hard questions are hard for both.
Comparing per-query differences cancels that shared difficulty, so it is much more sensitive
than comparing two separate averages.

Several comparisons at once make a lucky p-value more likely (try 20 and one will look
significant). holm() corrects for that, so the reported p-values stay honest.

All randomness comes from a fixed seed, so the same data always gives the same numbers.
"""
from collections import namedtuple

import numpy as np

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20240601
DEFAULT_CONFIDENCE = 0.95
TIE_TOLERANCE = 1e-9  # a per-query difference smaller than this counts as "equal"

Comparison = namedtuple(
    "Comparison", "mean_a mean_b difference ci_low ci_high p_value better worse equal"
)


def _check_resamples(resamples):
    if resamples < 100:
        raise ValueError(f"resamples must be at least 100, got {resamples}")


def paired_differences(scores_a, scores_b):
    """Per-query (b - a) as an array, queries in sorted id order. Positive means b is better."""
    if set(scores_a) != set(scores_b):
        raise ValueError("the two systems were not scored on the same queries")
    if not scores_a:
        raise ValueError("there are no queries to compare")
    query_ids = sorted(scores_a)
    return np.array([scores_b[q] - scores_a[q] for q in query_ids], dtype=np.float64)


def bootstrap_ci(values, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED, confidence=DEFAULT_CONFIDENCE):
    """Percentile bootstrap interval for the mean of values: (low, high)."""
    _check_resamples(resamples)
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("there are no values to resample")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[picks].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def sign_flip_p(differences, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED):
    """Two-sided p-value that the true mean difference is zero (paired randomisation test).

    The "+1" in both places counts the observed data as one of the possible arrangements,
    which keeps p from ever being exactly 0: with 10,000 flips the smallest p is about 0.0001.
    """
    _check_resamples(resamples)
    differences = np.asarray(differences, dtype=np.float64)
    if differences.size == 0:
        raise ValueError("there are no differences to test")
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(resamples, differences.size)) * 2 - 1
    flipped_means = np.abs((signs * differences).mean(axis=1))
    observed = abs(differences.mean())
    at_least_as_large = int(np.count_nonzero(flipped_means >= observed - 1e-12))
    return (at_least_as_large + 1) / (resamples + 1)


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, same order as the input.

    Smallest p is multiplied by the number of tests, the next by one less, and so on; an
    adjusted value is never smaller than one before it and never above 1.
    """
    p_values = list(p_values)
    count = len(p_values)
    order = sorted(range(count), key=lambda i: p_values[i])
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def compare(scores_a, scores_b, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED):
    """Compare system b against system a on the same queries ({query_id: nDCG@10} each).

    The difference is b - a. The p-value here is the raw one; apply holm() across all the
    comparisons you report.
    """
    differences = paired_differences(scores_a, scores_b)
    low, high = bootstrap_ci(differences, resamples, seed)
    # a different seed stream for the test than for the interval, so they are independent
    p_value = sign_flip_p(differences, resamples, seed + 1)
    better = int(np.count_nonzero(differences > TIE_TOLERANCE))
    worse = int(np.count_nonzero(differences < -TIE_TOLERANCE))
    return Comparison(
        mean_a=float(np.mean([scores_a[q] for q in scores_a])),
        mean_b=float(np.mean([scores_b[q] for q in scores_b])),
        difference=float(differences.mean()),
        ci_low=low,
        ci_high=high,
        p_value=p_value,
        better=better,
        worse=worse,
        equal=int(differences.size) - better - worse,
    )