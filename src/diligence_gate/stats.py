"""Preregistered statistical analysis utilities.

Matches Kristian's backstop-diagnosis / Latch methodology:
- Wilson 95% binomial confidence bounds
- Paired bootstrap 95% confidence intervals
- Paired sign-flip permutation test
- Exact McNemar test
- Holm-Bonferroni family-wise error correction
- Cohen's kappa for judge stability
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_bootstrap_ci(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(arm_b - arm_a)."""
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("arm_a and arm_b must be non-empty sequences of equal length.")
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "n": int(diffs.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diffs.mean()),
        "ci_low": lo,
        "ci_high": hi,
    }


def paired_permutation_pvalue(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    two_sided: bool = True,
) -> float:
    """Paired sign-flip permutation p-value for mean(arm_b - arm_a)."""
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    diffs = b - a
    obs = float(diffs.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, diffs.size))
    null_means = (signs * diffs).mean(axis=1)
    if two_sided:
        extreme = int(np.sum(np.abs(null_means) >= abs(obs) - 1e-12))
    else:
        extreme = int(np.sum(null_means >= obs - 1e-12))
    return (extreme + 1.0) / (n_resamples + 1.0)


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Exact two-sided McNemar p-value given discordant counts."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    return float(binomtest(min(b_only, a_only), n, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, float | bool]]:
    """Step-down Holm-Bonferroni correction across named hypotheses."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    results: dict[str, dict[str, float | bool]] = {}
    running_max = 0.0
    rejected_so_far = True
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj
        sig = rejected_so_far and (adj < alpha)
        if not sig:
            rejected_so_far = False
        results[name] = {"raw_p": float(p), "adj_p": float(adj), "significant": bool(sig)}
    return results


def cohens_kappa(y1: Sequence[int | bool], y2: Sequence[int | bool]) -> float:
    """Binary Cohen's kappa for judge or annotator agreement."""
    a = np.asarray([int(bool(x)) for x in y1])
    b = np.asarray([int(bool(x)) for x in y2])
    if a.shape != b.shape or a.size == 0:
        raise ValueError("y1 and y2 must be non-empty sequences of equal length.")
    po = float(np.mean(a == b))
    p1 = float(np.mean(a == 1)) * float(np.mean(b == 1))
    p0 = float(np.mean(a == 0)) * float(np.mean(b == 0))
    pe = p1 + p0
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)
