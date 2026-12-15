"""Paired pass@1 differences on a common ordered set of tasks."""

import math
import random
from collections.abc import Sequence


def compare(before: Sequence[int], after: Sequence[int]) -> dict:
    """Resample whole tasks and apply the exact two-sided McNemar test."""
    if not before or len(before) != len(after):
        raise ValueError("Expected two equally sized, nonempty samples")
    if any(x not in (0, 1) for values in (before, after) for x in values):
        raise ValueError("Scores must be binary")

    differences = [b - a for a, b in zip(before, after, strict=True)]
    better = differences.count(1)
    worse = differences.count(-1)
    n = better + worse
    tail = sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n

    # Preserve the original resampling order, seed and percentile indices.
    rng = random.Random(20261112)
    size = len(differences)
    draws = 20_000
    bootstrap = sorted(
        100 * sum(differences[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(draws)
    )
    return {
        "delta_pp": 100 * (better - worse) / size,
        "better": better,
        "worse": worse,
        "mcnemar_exact_two_sided_p": min(1.0, 2 * tail),
        "bootstrap_95_pp": [bootstrap[draws // 40], bootstrap[39 * draws // 40]],
    }
