"""v11 step 1: fitting and evaluation helpers of the DistFormer-protocol baselines (scripts/91_v11_baselines.py).

Everything fitted here takes TRAIN rows only (the caller passes them); nothing in this module knows about the val split.
Metrics follow the depth-estimation convention used by DistFormer / Zhu & Fang:
  AbsRel = mean |p-g|/g,  SqRel = mean (p-g)^2/g,  RMSE = sqrt(mean (p-g)^2),  RMSElog = sqrt(mean (log p - log g)^2),
  delta_k = share of objects with max(p/g, g/p) < 1.25^k.
"""

import numpy as np
import pandas as pd

from ..fusion import fit_cue, fuse_log
from ..geometry import z_from_height
from ..v6 import camera_key, gp_z

METRICS = ["abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3"]
_SQRT_METRICS = (
    "rmse",
    "rmse_log",
)  # their per-object value is a squared error; sqrt is taken after averaging
_COLS = ["abs_rel", "sq_rel", "se", "se_log", "d1", "d2", "d3"]
_COL_OF = dict(zip(METRICS, _COLS))
BIN_EDGES_M = [0.0, 10.0, 20.0, 40.0, np.inf]
BIN_NAMES = ["0-10", "10-20", "20-40", "40+"]


# ------------------------------------------------------------------ metrics
def per_object(pred, gt) -> np.ndarray:
    """(N,7) per-object values whose means give the metrics (squared errors for the two RMSE metrics)."""
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    ratio = np.maximum(p / g, g / p)
    return np.column_stack(
        [
            np.abs(p - g) / g,
            (p - g) ** 2 / g,
            (p - g) ** 2,
            (np.log(p) - np.log(g)) ** 2,
            ratio < 1.25,
            ratio < 1.25**2,
            ratio < 1.25**3,
        ]
    ).astype(float)


def point_metrics(pred, gt) -> dict:
    m = per_object(pred, gt).mean(0)
    out = dict(
        zip(
            METRICS,
            [
                float(np.sqrt(v)) if k in _SQRT_METRICS else float(v)
                for k, v in zip(METRICS, m)
            ],
        )
    )
    out["med_abs_rel"] = float(np.median(np.abs(np.asarray(pred, float) - np.asarray(gt, float)) / np.asarray(gt, float)))
    out["n"] = int(len(np.asarray(gt)))
    return out


def bin_of(gt) -> np.ndarray:
    return np.array(BIN_NAMES)[
        np.searchsorted(BIN_EDGES_M, np.asarray(gt, float), side="right") - 1
    ]


# ------------------------------------------------------------------ cluster bootstrap (unit = dHash image cluster)
def _cluster_sums(values, clusters):
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    n_c = idx.max() + 1
    sums = np.stack(
        [
            np.bincount(idx, weights=values[:, k], minlength=n_c)
            for k in range(values.shape[1])
        ],
        axis=1,
    )
    return sums, np.bincount(idx, minlength=n_c).astype(float)


def _boot_means(sums, cnts, n_boot, seed, chunk=200):
    """(n_boot, K) bootstrap means over clusters. One RandomState(seed) draw sequence, so a and b of a paired call share resamples."""
    rng = np.random.RandomState(seed)
    out = []
    for s in range(0, n_boot, chunk):
        pick = rng.randint(0, len(cnts), size=(min(chunk, n_boot - s), len(cnts)))
        out.append(sums[pick].sum(1) / cnts[pick].sum(1)[:, None])
    return np.concatenate(out)


def _finish(est, boot, metrics):
    res = {}
    for m in metrics:
        k = METRICS.index(m)
        e, b = est[k], boot[:, k]
        if m in _SQRT_METRICS:
            e, b = np.sqrt(e), np.sqrt(b)
        lo, hi = np.percentile(b, [2.5, 97.5])
        res[m] = dict(est=float(e), lo=float(lo), hi=float(hi))
    return res


def cluster_ci(pred, gt, clusters, n_boot: int, seed: int, metrics=METRICS) -> dict:
    """{metric: {est, lo, hi}} with a percentile 95% interval from resampling whole clusters."""
    sums, cnts = _cluster_sums(per_object(pred, gt), clusters)
    return _finish(
        sums.sum(0) / cnts.sum(), _boot_means(sums, cnts, n_boot, seed), metrics
    )


def paired_ci(
    pred_a, pred_b, gt, clusters, n_boot: int, seed: int, metrics=("abs_rel",)
) -> dict:
    """{metric: {est, lo, hi}} of metric(a) - metric(b) on the same objects with the same cluster resamples."""
    sa, cnts = _cluster_sums(per_object(pred_a, gt), clusters)
    sb, _ = _cluster_sums(per_object(pred_b, gt), clusters)
    ba, bb = _boot_means(sa, cnts, n_boot, seed), _boot_means(sb, cnts, n_boot, seed)
    res = {}
    for m in metrics:
        k = METRICS.index(m)
        ea, eb, xa, xb = (
            sa.sum(0)[k] / cnts.sum(),
            sb.sum(0)[k] / cnts.sum(),
            ba[:, k],
            bb[:, k],
        )
        if m in _SQRT_METRICS:
            ea, eb, xa, xb = np.sqrt(ea), np.sqrt(eb), np.sqrt(xa), np.sqrt(xb)
        lo, hi = np.percentile(xa - xb, [2.5, 97.5])
        res[m] = dict(est=float(ea - eb), lo=float(lo), hi=float(hi))
    return res


# ------------------------------------------------------------------ fitted baselines
def fit_class_height(df: pd.DataFrame, z_ref_col: str, classes) -> dict:
    """V2-M prior: H[class] = median(z_ref * box_h / f_y) over the given (TRAIN) rows. Needs columns type, box_h, fy, z_ref_col."""
    sub = df[df.type.isin(classes)]
    return (
        (sub[z_ref_col] * sub.box_h / sub.fy)
        .groupby(sub.type)
        .median()
        .astype(float)
        .to_dict()
    )


def height_z(fy, box_h, classes, H: dict) -> np.ndarray:
    """Z = f_y * H[class] / box_h (B1 with fixed textbook H, V2-M with a fitted H)."""
    return z_from_height(fy, np.array([H[c] for c in classes], float), box_h)


def gp_offsets(
    det: pd.DataFrame, H: dict, cfg: dict, min_dets: int, min_box_h: float
) -> dict:
    """Camera self-calibration of the ground-plane cue: camera -> {offset, n, used}. offset = median log(GP / V2-M) over the
    detections of that camera (rows of `det`: fy, cy, y1, y2, img_h, cls; TRAIN detections only). A camera with fewer than
    `min_dets` usable detections gets offset 0 (no correction) and used=False."""
    h = (det.y2 - det.y1).to_numpy(float)
    v2 = height_z(det.fy.to_numpy(float), h, det.cls, H)
    e = np.log(gp_z(det, cfg) / v2)
    e = np.where(h >= min_box_h, e, np.nan)
    key = camera_key(det.fy, det.cy)
    out = {}
    for k in np.unique(key):
        v = e[key == k]
        n = int(np.isfinite(v).sum())
        used = n >= min_dets
        out[str(k)] = dict(
            offset=float(np.nanmedian(v)) if used else 0.0, n=n, used=bool(used)
        )
    return out


def fuc_cues(b: pd.DataFrame, H: dict, offsets: dict, cfg: dict) -> dict:
    """Raw V2-M and offset-corrected ground-plane distances of the box rows b (fy, cy, y1, y2, img_h, cls)."""
    v2m = height_z(b.fy.to_numpy(float), (b.y2 - b.y1).to_numpy(float), b.cls, H)
    corr = np.exp(
        -np.array(
            [
                offsets.get(str(k), dict(offset=0.0))["offset"]
                for k in camera_key(b.fy, b.cy)
            ]
        )
    )
    return dict(v2m=v2m, gpc=gp_z(b, cfg) * corr)


def fit_fuc(b: pd.DataFrame, z_ref, H: dict, offsets: dict, cfg: dict) -> dict:
    """Bias / sigma(Z) of the two FUc cues on TRAIN rows b against z_ref (V2-M bias fixed to 0, as dtt.v6.fit_cues)."""
    v6, c = cfg["v6"], fuc_cues(b, H, offsets, cfg)
    return dict(
        v2m=fit_cue(
            c["v2m"], z_ref, v6["sigma_z_bins_m"], v6["sigma_min"], fix_bias=0.0
        ),
        gpc=fit_cue(c["gpc"], z_ref, v6["sigma_z_bins_m"], v6["sigma_min"]),
    )


def apply_fuc(
    b: pd.DataFrame, H: dict, offsets: dict, P: dict, cfg: dict
) -> np.ndarray:
    c = fuc_cues(b, H, offsets, cfg)
    return fuse_log([c["v2m"], c["gpc"]], [P["v2m"], P["gpc"]])


def holdout_by_cluster(clusters, frac: float, seed: int) -> np.ndarray:
    """Boolean mask: about `frac` of the rows, chosen as whole clusters (seeded), never overshooting the target."""
    clusters = np.asarray(clusters)
    ids, counts = np.unique(clusters, return_counts=True)
    target, taken, hold = int(round(frac * len(clusters))), 0, set()
    for k in np.random.RandomState(seed).permutation(len(ids)):
        if taken + counts[k] <= target:
            hold.add(ids[k])
            taken += counts[k]
    return np.isin(clusters, list(hold))
