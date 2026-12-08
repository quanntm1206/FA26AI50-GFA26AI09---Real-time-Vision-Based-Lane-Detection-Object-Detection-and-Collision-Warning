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


# ---------- v4 audit: clustered bootstrap, repeatability ----------
def bootstrap_mean_clustered(values, clusters, n: int, seed: int) -> dict:
    """Mean of `values` with a bootstrap that resamples whole clusters (track ids, dHash clusters, ...).
    Per-cluster sums are computed once, so the cost does not depend on the number of objects. Returns est, lo, hi (95 %)."""
    sums, cnts = _frame_sums(values, clusters)
    pick = np.random.RandomState(seed).randint(0, len(sums), size=(n, len(sums)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(est=float(sums.sum() / cnts.sum()), lo=float(lo), hi=float(hi))


def bootstrap_diff_clustered(a, b, clusters, n: int, seed: int) -> dict:
    """mean(a) - mean(b) on the SAME objects, same cluster resamples. a, b: per-object values."""
    sa, cnts = _frame_sums(a, clusters)
    sb, _ = _frame_sums(b, clusters)
    pick = np.random.RandomState(seed).randint(0, len(sa), size=(n, len(sa)))
    boot = sa[pick].sum(1) / cnts[pick].sum(1) - sb[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(est=float(sa.sum() / cnts.sum() - sb.sum() / cnts.sum()), lo=float(lo), hi=float(hi))


def bootstrap_median_clustered(values, clusters, n: int, seed: int, chunk: int = 100) -> dict:
    """Median of `values` with a cluster bootstrap. A resample is a vector of cluster counts; every object gets the
    count of its cluster as weight, and the weighted median is read from the cumulative weights of the sorted values."""
    values = np.asarray(values, float)
    _, cidx = np.unique(np.asarray(clusters), return_inverse=True)
    n_c = cidx.max() + 1
    order = np.argsort(values)
    v, c = values[order], cidx[order]
    rng = np.random.RandomState(seed)
    boot = []
    for s in range(0, n, chunk):
        pick = rng.randint(0, n_c, size=(min(chunk, n - s), n_c))
        counts = np.stack([np.bincount(p, minlength=n_c) for p in pick])      # (chunk, n_c)
        cum = np.cumsum(counts[:, c], axis=1)                                 # (chunk, n_objects)
        boot.append(v[(cum >= cum[:, -1:] / 2).argmax(axis=1)])
    lo, hi = np.percentile(np.concatenate(boot), [2.5, 97.5])
    return dict(est=float(np.median(values)), lo=float(lo), hi=float(hi))


def repeatability(e, track, t, rc_factor: float, min_obs: int = 5) -> dict:
    """How repeatable is a log distance error e = log(Z_hat / Z) when the same object is seen again and again?
    Per track with >= min_obs observations: fit a straight line e(t) and keep the residuals.
      sigma_within  = pooled std of those residuals (sum of squares / (n_obs - 2 per track): the line costs 2 dof)
      sigma_between = std of the track means of e
      icc = sb^2 / (sb^2 + sw^2)   (share of the error variance that belongs to the track, not to the frame)
      rc  = rc_factor * sigma_within   (repeatability coefficient; the paper-style 2.77 = 1.96*sqrt(2))
      bias = mean(e) over the observations of those tracks."""
    df = pd.DataFrame(dict(e=np.asarray(e, float), track=np.asarray(track), t=np.asarray(t, float)))
    df = df[np.isfinite(df.e)]
    ssr, dof, means, n_obs, used = 0.0, 0, [], 0, []
    for _, g in df.groupby("track"):
        if len(g) < min_obs:
            continue
        resid = g.e.to_numpy() - np.polyval(np.polyfit(g.t.to_numpy(), g.e.to_numpy(), 1), g.t.to_numpy())
        ssr += float(np.sum(resid ** 2)); dof += len(g) - 2
        means.append(g.e.mean()); n_obs += len(g); used.append(g.e.to_numpy())
    if len(means) < 2:
        return dict(n_tracks=len(means), n_obs=n_obs, bias=None, sigma_within=None, sigma_between=None, icc=None, rc=None)
    sw, sb = float(np.sqrt(ssr / dof)), float(np.std(means, ddof=1))
    return dict(n_tracks=len(means), n_obs=n_obs, bias=float(np.concatenate(used).mean()), sigma_within=sw, sigma_between=sb,
                icc=sb ** 2 / (sb ** 2 + sw ** 2), rc=rc_factor * sw)
