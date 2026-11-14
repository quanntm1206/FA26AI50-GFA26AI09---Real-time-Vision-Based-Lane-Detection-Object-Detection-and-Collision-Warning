"""v12 T3: robust scale change of an object between two frames from KLT-tracked corner points inside its (shrunk) box.

scale = median over point pairs of |p1_i - p1_j| / |p0_i - p0_j|  (p0 in frame t-k, p1 in frame t), with outlier rejection:
  * forward-backward KLT check (`fb_px`), pairs of points closer than `min_pair_px` dropped (ratio too noisy);
  * MAD gate on the log pair ratios (`mad_k` robust sigmas around the median); a point is dropped when fewer than `min_inl_frac` of
    its pairs pass the gate; the median is recomputed over the pairs of the kept points (RANSAC-like consensus, deterministic);
  * quality: n_inl (kept points) and sd = robust sigma of the log pair ratios / sqrt(max(n_inl - 1, 1)) (std of the log scale estimate).
Feeds dtt.ttc_multi.MultiCueEKF as a second measurement (k, logtau, sd, dt) with logtau = ln(Z_t / Z_{t-k}) = -ln(scale).
OpenCV only (available on Android); corner search and KLT run on a window around the box (ROI), not on the whole frame."""

import cv2
import numpy as np

DEFAULT = dict(
    shrink=0.15,  # box core = box shrunk by this fraction of w / h on every side
    max_corners=60,
    quality=0.01,
    min_dist_px=3,
    min_pts=8,
    win=21,
    levels=3,
    fb_px=1.0,
    min_pair_px=8.0,
    mad_k=3.0,
    min_inl_frac=0.5,
    min_box_px=16.0,
    roi_pad_px=24.0,  # window searched around the box (corner detection + KLT)
    roi_pad_frac=0.3,
)
MAD_TO_STD = 1.4826


def core_mask(shape, box, shrink):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    a, b = int(round(max(0, x1 + shrink * w))), int(round(max(0, y1 + shrink * h)))
    c, d = (
        int(round(min(shape[1], x2 - shrink * w))),
        int(round(min(shape[0], y2 - shrink * h))),
    )
    m = np.zeros(shape, np.uint8)
    if c > a and d > b:
        m[b:d, a:c] = 255
    return m


def pair_log_ratios(p0, p1, min_pair_px):
    """(log ratio, i, j) of all pairs whose frame-0 distance >= min_pair_px."""
    i, j = np.triu_indices(len(p0), 1)
    d0 = np.hypot(*(p0[i] - p0[j]).T)
    d1 = np.hypot(*(p1[i] - p1[j]).T)
    ok = (d0 >= min_pair_px) & (d1 > 0)
    return np.log(d1[ok] / d0[ok]), i[ok], j[ok]


def robust_log_scale(p0, p1, p=DEFAULT):
    """Robust ln(scale) from matched points. Returns dict(logs, sd, n_inl, n_pts, ok)."""
    n = len(p0)
    out = dict(logs=np.nan, sd=np.nan, n_inl=0, n_pts=n, ok=False)
    if n < p["min_pts"]:
        return out
    lr, i, j = pair_log_ratios(p0, p1, p["min_pair_px"])
    if len(lr) < 10:
        return out
    m = np.median(lr)
    sig = max(MAD_TO_STD * np.median(np.abs(lr - m)), 1e-4)
    good = np.abs(lr - m) <= p["mad_k"] * sig
    votes, tot = np.zeros(n), np.zeros(n)
    for idx in (i, j):
        np.add.at(votes, idx, good)
        np.add.at(tot, idx, 1.0)
    keep = (votes / np.maximum(tot, 1)) >= p["min_inl_frac"]
    n_inl = int(keep.sum())
    if n_inl < p["min_pts"]:
        return out
    both = keep[i] & keep[j]
    if both.sum() < 10:
        return out
    lr2 = lr[both]
    m2 = float(np.median(lr2))
    sig2 = max(MAD_TO_STD * float(np.median(np.abs(lr2 - m2))), 1e-4)
    out.update(logs=m2, sd=sig2 / np.sqrt(max(n_inl - 1, 1)), n_inl=n_inl, ok=True)
    return out


def roi_of(shape, box, p):
    """integer ROI (x0, y0, x1, y1) = box padded by max(roi_pad_px, roi_pad_frac * side), clipped to the image: KLT and the corner search
    only look at this window (the corner detector would otherwise scan the whole frame)."""
    x1, y1, x2, y2 = box
    pad = max(p["roi_pad_px"], p["roi_pad_frac"] * max(x2 - x1, y2 - y1))
    return (int(max(0, np.floor(x1 - pad))), int(max(0, np.floor(y1 - pad))), int(min(shape[1], np.ceil(x2 + pad))), int(min(shape[0], np.ceil(y2 + pad))))


def klt_scale(g0, g1, box0, p=DEFAULT):
    """Scale of the object with box `box0` (xyxy, frame t-k) between gray frames g0 (t-k) and g1 (t). Returns robust_log_scale dict
    (+ 'n_klt' tracked points); ok=False when the box is small / not enough corners or tracks."""
    x1, y1, x2, y2 = box0
    fail = dict(logs=np.nan, sd=np.nan, n_inl=0, n_pts=0, ok=False, n_klt=0)
    if min(x2 - x1, y2 - y1) < p["min_box_px"]:
        return fail
    X0, Y0, X1, Y1 = roi_of(g0.shape, box0, p)
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return fail
    r0, r1 = g0[Y0:Y1, X0:X1], g1[Y0:Y1, X0:X1]
    pts = cv2.goodFeaturesToTrack(r0, p["max_corners"], p["quality"], p["min_dist_px"], mask=core_mask(r0.shape, (x1 - X0, y1 - Y0, x2 - X0, y2 - Y0), p["shrink"]))
    if pts is None or len(pts) < p["min_pts"]:
        return dict(fail, n_pts=0 if pts is None else len(pts))
    lk = dict(winSize=(p["win"], p["win"]), maxLevel=p["levels"], criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(r0, r1, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(r1, r0, nxt, None, **lk)
    fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb <= p["fb_px"])
    p0, p1 = pts.reshape(-1, 2)[good].astype(float), nxt.reshape(-1, 2)[good].astype(float)
    r = robust_log_scale(p0, p1, p)
    r["n_klt"] = int(good.sum())
    return r


def logtau_of(r) -> float:
    """MultiCueEKF measurement ln(Z_t / Z_{t-k}) = -ln(scale)."""
    return -float(r["logs"])
