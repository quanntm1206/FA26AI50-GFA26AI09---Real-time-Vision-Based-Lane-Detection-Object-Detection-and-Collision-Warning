from __future__ import annotations

import math

import numpy as np

from .bins import bin_label


def distance_metrics(pred, gt) -> dict:
    """KITTI-style per-object metrics. NaN/<=0 prediction = abstain (counts against coverage only)."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    total = int(gt.size)
    ok = np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "coverage": 0.0 if total else math.nan, "abs_rel": math.nan, "mae": math.nan,
                "rmse": math.nan, "delta1": math.nan, "p90_abs_err": math.nan}
    p, g = pred[ok], gt[ok]
    err = np.abs(p - g)
    ratio = np.maximum(p / g, g / p)
    return {"n": n, "coverage": n / total, "abs_rel": float(np.mean(err / g)), "mae": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err**2))), "delta1": float(np.mean(ratio < 1.25)),
            "p90_abs_err": float(np.percentile(err, 90))}


def binned_metrics(pred, gt, bins) -> dict[str, dict]:
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (gt >= lo) & (gt < hi)
        out[bin_label(float(lo), float(hi))] = distance_metrics(pred[m], gt[m])
    return out
