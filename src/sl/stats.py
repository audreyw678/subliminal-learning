"""Bootstrap confidence intervals, clustered by eval question."""

from __future__ import annotations

import numpy as np


def cluster_bootstrap(
    groups: list[np.ndarray], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of binary outcomes with a CI that resamples whole questions (clusters).

    Returns (point, lo, hi).
    """
    sums = np.array([g.sum() for g in groups], dtype=float)
    counts = np.array([len(g) for g in groups], dtype=float)
    point = sums.sum() / counts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def paired_diff_bootstrap(
    groups_a: list[np.ndarray],
    groups_b: list[np.ndarray],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Difference in rates (a - b), resampling the same questions for both conditions.

    groups_a[i] and groups_b[i] must be answers to the same question i.
    """
    if len(groups_a) != len(groups_b):
        raise ValueError("conditions must share the same questions")
    sa = np.array([g.sum() for g in groups_a], dtype=float)
    ca = np.array([len(g) for g in groups_a], dtype=float)
    sb = np.array([g.sum() for g in groups_b], dtype=float)
    cb = np.array([len(g) for g in groups_b], dtype=float)
    point = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups_a), size=(n_boot, len(groups_a)))
    boots = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
