"""Exact / nonparametric stats for TTC proof protocol."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon


def mcnemar_exact(n01: int, n10: int) -> dict:
    """Exact McNemar two-sided on discordant pairs (b=n01, c=n10).

    n01: positive under arm B only; n10: positive under arm A only.
    """
    n01, n10 = int(n01), int(n10)
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "n_discordant": 0, "p_value": 1.0}
    # H0: P(A+B-) = P(A-B+); exact binomial on n10 among discordant
    p = binomtest(n10, n, 0.5, alternative="two-sided").pvalue
    return {"n01": n01, "n10": n10, "n_discordant": n, "p_value": float(p)}


def paired_binary_mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict:
    if len(a) != len(b):
        raise ValueError("paired series length mismatch")
    n01 = n10 = 0
    for x, y in zip(a, b):
        if (not x) and y:
            n01 += 1
        elif x and (not y):
            n10 += 1
    return mcnemar_exact(n01, n10)


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict:
    d = np.asarray([x for x in diffs if x is not None and math.isfinite(float(x))], dtype=float)
    d = d[d != 0]
    if d.size < 1:
        return {"n": 0, "statistic": None, "p_value": 1.0}
    if d.size < 10:
        # SciPy needs enough samples; fall back to sign test via binomial
        pos = int(np.sum(d > 0))
        p = binomtest(pos, d.size, 0.5, alternative="two-sided").pvalue
        return {"n": int(d.size), "statistic": None, "p_value": float(p), "method": "sign_test"}
    stat, p = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    return {"n": int(d.size), "statistic": float(stat), "p_value": float(p), "method": "wilcoxon"}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float | None]:
    if n <= 0:
        return [None, None]
    from scipy.stats import beta

    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def poisson_rate_ci(count: int, minutes: float, per: float = 10.0, alpha: float = 0.05) -> list[float]:
    """Exact Poisson CI for rate per `per` minutes."""
    from scipy.stats import chi2

    if minutes <= 0:
        return [float("nan"), float("nan")]
    scale = per / minutes
    if count == 0:
        lo = 0.0
    else:
        lo = float(chi2.ppf(alpha / 2, 2 * count) / 2.0) * scale
    hi = float(chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2.0) * scale
    return [lo, hi]


def holm(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        factor = m - rank
        val = min(1.0, float(p_values[i]) * factor)
        running = max(running, val)
        adj[i] = running
    return adj


def bootstrap_mean(values: Sequence[float], n_boot: int = 10000, seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return {"mean": None, "ci95": [None, None]}
    means = []
    for _ in range(n_boot):
        means.append(float(np.mean(rng.choice(x, size=x.size, replace=True))))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.mean(x)), "ci95": [float(lo), float(hi)]}
