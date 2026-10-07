from __future__ import annotations

import numpy as np

DEFAULT_CHUNK = 1000  # resamples per chunk: bounds memory at chunk * n int64


def paired_bootstrap(err_a, err_b, *, n_resamples: int = 10_000, seed: int = 17, chunk: int = DEFAULT_CHUNK) -> dict:
    """Paired bootstrap of mean(err_a - err_b). better = CI95 upper bound < 0 (a has lower error)."""
    a, b = np.asarray(err_a, float), np.asarray(err_b, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired errors must be non-empty and the same shape")
    d = a - b
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        means[start:start + k] = d[rng.integers(0, d.size, size=(k, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "better": bool(hi < 0), "n": int(d.size)}
