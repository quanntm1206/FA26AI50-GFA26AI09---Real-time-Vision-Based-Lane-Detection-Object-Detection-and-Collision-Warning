"""Distance metrics, per-group breakdown and bootstrap over frames."""

import numpy as np
import pandas as pd


def abs_rel(pred, gt):
    return float(np.mean(np.abs(pred - gt) / gt))


def mae(pred, gt):
    return float(np.mean(np.abs(pred - gt)))


def rmse(pred, gt):
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def delta10(pred, gt):
    """Share of objects with relative error < 10 %."""
    return float(np.mean(np.abs(pred - gt) / gt < 0.10))


def bias(pred, gt):
    """Mean SIGNED relative error (pred-gt)/gt: negative = under-estimates distance."""
    return float(np.mean((pred - gt) / gt))


def all_metrics(pred, gt) -> dict:
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return dict(
        n=int(len(gt)),
        abs_rel=abs_rel(pred, gt),
        mae=mae(pred, gt),
        rmse=rmse(pred, gt),
        delta10=delta10(pred, gt),
        bias=bias(pred, gt),
    )


def bin_names(edges) -> list:
    """edges [0,20,40,60] -> ['0-20','20-40','40-60','>60']."""
    return [f"{int(a)}-{int(b)}" for a, b in zip(edges[:-1], edges[1:])] + [f">{int(edges[-1])}"]


def bin_labels(z, edges) -> np.ndarray:
    """Distance bin name of every z."""
    return np.array(bin_names(edges))[np.searchsorted(edges, np.asarray(z), side="right") - 1]


def by_group(pred, gt, groups) -> dict:
    """Metrics per distinct value of `groups` (same length arrays)."""
    pred, gt, groups = (
        np.asarray(pred, float),
        np.asarray(gt, float),
        np.asarray(groups),
    )
    return {
        str(g): all_metrics(pred[groups == g], gt[groups == g])
        for g in pd.unique(groups)
    }


def per_object_value(pred, gt, metric: str) -> np.ndarray:
    """One number per object whose mean is the metric (rmse: squared error, sqrt is taken after averaging)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return {
        "abs_rel": np.abs(pred - gt) / gt,
        "mae": np.abs(pred - gt),
        "rmse": (pred - gt) ** 2,
        "delta10": (np.abs(pred - gt) / gt < 0.10).astype(float),
        "bias": (pred - gt) / gt,
    }[metric]


def _frame_sums(values, frames):
    _, fidx = np.unique(np.asarray(frames), return_inverse=True)
    n_f = fidx.max() + 1
    return np.bincount(
        fidx, weights=np.asarray(values, float), minlength=n_f
    ), np.bincount(fidx, minlength=n_f).astype(float)


def bootstrap_mean(
    values, frames, n_boot: int, seed: int, metric: str = "abs_rel"
) -> dict:
    """Bootstrap over FRAMES (objects of one frame stay together). values: per-object numbers (see per_object_value).
    Returns the point estimate and the 95 % percentile interval."""
    sums, cnts = _frame_sums(values, frames)
    pick = np.random.RandomState(seed).randint(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    est = sums.sum() / cnts.sum()
    if metric == "rmse":
        est, boot = np.sqrt(est), np.sqrt(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(est=float(est), lo=float(lo), hi=float(hi))


def bootstrap_diff(
    values_a, values_b, frames, n_boot: int, seed: int, metric: str = "abs_rel"
) -> dict:
    """Paired difference metric(a) - metric(b) on the SAME objects with the same frame resamples.
    If the 95 % interval excludes 0 the difference is not just sampling noise."""
    sa, cnts = _frame_sums(values_a, frames)
    sb, _ = _frame_sums(values_b, frames)
    pick = np.random.RandomState(seed).randint(0, len(sa), size=(n_boot, len(sa)))
    ma, mb = sa[pick].sum(1) / cnts[pick].sum(1), sb[pick].sum(1) / cnts[pick].sum(1)
    ea, eb = sa.sum() / cnts.sum(), sb.sum() / cnts.sum()
    if metric == "rmse":
        ma, mb, ea, eb = np.sqrt(ma), np.sqrt(mb), np.sqrt(ea), np.sqrt(eb)
    lo, hi = np.percentile(ma - mb, [2.5, 97.5])
    return dict(est=float(ea - eb), lo=float(lo), hi=float(hi))
