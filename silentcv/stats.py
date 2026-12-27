"""Numbers for the results table."""

from math import comb

import numpy as np


def pass_at_k(passed, attempts, k):
    """Chance that at least one of k attempts passes, estimated without bias from all attempts.

    It is 1 minus the share of k-sized groups of attempts in which every attempt failed.
    """
    if not 1 <= k <= attempts:
        raise ValueError("k must be between 1 and the number of attempts")
    return 1 - comb(attempts - passed, k) / comb(attempts, k)


def bootstrap_interval(values, repeats=10_000, level=0.95, seed=0):
    """Confidence interval for the mean of per-task values.

    We draw whole tasks again and again, because attempts at one task are not independent.
    """
    values = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(len(values), size=(repeats, len(values)))
    means = values[picks].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
