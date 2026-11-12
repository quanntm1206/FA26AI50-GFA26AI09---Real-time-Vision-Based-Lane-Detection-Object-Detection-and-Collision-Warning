# vendored from Distance_TTC_v2@f4c7ada:src/dtt/fusion.py
"""v6: combine distance cues by their uncertainty (log space) and the per-frame scale of a depth model.

Each cue i gives Z_i. On the fit set its log error e_i = log(Z_i / Z_ref) is summarised by a bias (median) and a spread
sigma_i(Z) = a + b*Z (robust std per distance bin, line fitted through the bins). The fused distance is
log Z = sum(w_i * log Z_i') / sum(w_i), w_i = 1 / sigma_i(Z_i')^2, with Z_i' = Z_i * exp(-bias_i). Missing cues (NaN) drop out.
"""

import numpy as np

MAD_TO_STD = (
    1.4826  # robust std of a normal variable = 1.4826 * median absolute deviation
)


def robust_std(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (
        float(MAD_TO_STD * np.median(np.abs(x - np.median(x))))
        if len(x)
        else float("nan")
    )


def fit_cue(
    z_est, z_ref, bins, sigma_min: float, fix_bias: float = None, min_bin_n: int = 20
) -> dict:
    """Bias and sigma(Z) of one cue against the reference distance. fix_bias=0 keeps a cue unchanged (V2-M is the baseline)."""
    z_est, z_ref = np.asarray(z_est, float), np.asarray(z_ref, float)
    ok = np.isfinite(z_est) & (z_est > 0)
    e = np.log(z_est[ok] / z_ref[ok])
    bias = float(np.median(e)) if fix_bias is None else float(fix_bias)
    zc = z_est[ok] * np.exp(-bias)
    centres, stds, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (zc >= lo) & (zc < hi)
        if m.sum() >= min_bin_n:
            centres.append(float(np.median(zc[m])))
            stds.append(robust_std(e[m] - bias))
            counts.append(int(m.sum()))
    if len(centres) >= 2:
        b, a = np.polyfit(centres, stds, 1, w=np.sqrt(counts))
    else:  # too few bins: constant spread
        a, b = robust_std(e - bias), 0.0
    return dict(
        bias=bias,
        a=float(a),
        b=float(b),
        sigma_min=float(sigma_min),
        n=int(ok.sum()),
        bins=[dict(z=c, sigma=s, n=n) for c, s, n in zip(centres, stds, counts)],
    )


def corrected(z, p: dict):
    return np.asarray(z, float) * np.exp(-p["bias"])


def sigma(z, p: dict):
    return np.maximum(p["a"] + p["b"] * np.asarray(z, float), p["sigma_min"])


def fuse_log(estimates, params):
    """Inverse-variance fusion in log space. estimates: list of Z arrays (NaN = cue missing); params: matching fit_cue dicts."""
    num = np.zeros(len(np.asarray(estimates[0])))
    den = np.zeros_like(num)
    for z, p in zip(estimates, params):
        zc = corrected(z, p)
        ok = np.isfinite(zc) & (zc > 0)
        w = np.where(ok, 1.0 / sigma(np.where(ok, zc, 1.0), p) ** 2, 0.0)
        num += w * np.log(np.where(ok, zc, 1.0))
        den += w
    return np.where(den > 0, np.exp(num / np.where(den > 0, den, 1.0)), np.nan)


def frame_scale_loo(obj_frame, obj_det, det_frame, det_idx, det_ratio, min_n: int):
    """Per object: median of det_ratio (= Z_V2M / Z_FM of a detection) over the OTHER usable detections of its frame.
    obj_det = index of the object's own (matched) detection, -1 if none; it is never used for its own scale.
    Returns NaN where fewer than min_n other detections are usable. det_ratio NaN = detection not usable."""
    obj_frame, obj_det = np.asarray(obj_frame), np.asarray(obj_det)
    det_frame, det_idx, det_ratio = (
        np.asarray(det_frame),
        np.asarray(det_idx),
        np.asarray(det_ratio, float),
    )
    by_frame = {}
    for f, i, r in zip(det_frame, det_idx, det_ratio):
        if np.isfinite(r):
            by_frame.setdefault(f, []).append((i, r))
    out = np.full(len(obj_frame), np.nan)
    for k, (f, own) in enumerate(zip(obj_frame, obj_det)):
        others = [r for i, r in by_frame.get(f, []) if i != own]
        if len(others) >= min_n:
            out[k] = np.median(others)
    return out
