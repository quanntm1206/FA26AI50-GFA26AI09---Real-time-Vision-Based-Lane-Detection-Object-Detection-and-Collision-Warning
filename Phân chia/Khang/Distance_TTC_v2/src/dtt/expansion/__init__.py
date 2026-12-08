"""v10 dense optical-expansion cues: model wrappers (run in .venv_ttc) and box pooling (pure numpy, any venv)."""

import numpy as np


def box_core(box, shrink, shape):
    """Integer slice of the box shrunk by `shrink` (fraction of the size) per side, clipped to the image."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    H, W = shape[:2]
    a, b = int(max(0, round(x1 + dx))), int(min(W, round(x2 - dx)))
    c, d = int(max(0, round(y1 + dy))), int(min(H, round(y2 - dy)))
    return slice(c, max(d, c + 1)), slice(a, max(b, a + 1))


def pool_logtau(logtau_map, box=None, mask=None, shrink=0.15, clip=np.log(2)):
    """Robust per-object log tau from a dense map: median over the box core (or a mask).
    Returns (median, std of the median from the MAD, n pixels)."""
    if mask is not None:
        v = logtau_map[mask]
    else:
        ys, xs = box_core(box, shrink, logtau_map.shape)
        v = logtau_map[ys, xs].ravel()
    v = np.clip(v[np.isfinite(v)], -clip, clip)
    if len(v) < 10:
        return np.nan, np.nan, int(len(v))
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med, 1.2533 * mad / np.sqrt(len(v)), int(len(v))


def pixel_mid_paper(pred, gt, ok, clip=np.log(2)):
    """Per-image MiD as in gengshan-y/expansion eval_exp.py: prediction clipped to +-log 2, GT mask |log tau| < log 2,
    mean L1 x 1e4 (the benchmark number is the mean of this over the images)."""
    m = ok & (np.abs(gt) < clip)
    return float(np.abs(gt - np.clip(pred, -clip, clip))[m].mean() * 1e4)
