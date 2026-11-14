"""v12 D3: per-frame horizon row from the vanishing point of the two ego-lane polylines (CLRNet lanes).

Pipeline (all pure numpy, no model here):
  1. every lane polyline (N,2) of [x, y] pixels -> line x = a*y + b fitted on its LOWER part (the lowest `lower_frac` of the lane's own
     y extent, at least `min_pts` points and `min_span_px` rows; two-pass trimmed least squares);
  2. ego lanes = the left lane (a < 0, x at the image bottom left of the centre) and the right lane (a > 0, right of the centre)
     whose bottom intersections are closest to the image centre (same rule as Quan's `ego_geometry_indices`);
  3. VP = intersection of the two lines: y_vp = (b1 - b2) / (a2 - a1), x_vp = a1*y_vp + b1;
  4. confidence gate: both lanes present, slope angle (from vertical) of each lane in [angle_min_deg, angle_max_deg], a2 - a1 large
     enough, y_vp in [vp_lo*H, vp_hi*H], quality (shorter of the two fitted spans / (span_ref*H)) >= min_quality;
  5. temporal filter per sequence (`HorizonTracker`): median of the valid VP rows of the last `window` frames; a frame without a valid VP
     reuses the median while the newest valid VP is at most `max_age` frames old, else NaN (the caller falls back to cy, i.e. D2).
Single images: use `vp_row` only (no temporal state).
The horizon row replaces `cy + horizon_offset` in the ground-plane cue. Optional per-camera bias (`camera_bias`): median of (y_vp - cy)
over the label-free frames of ONE camera, subtracted from y_vp (self-calibration of lane-geometry bias; keeps the mean pitch of the
camera out of the estimate, per-frame pitch changes stay)."""

from collections import deque

import numpy as np

DEFAULT = dict(
    lower_frac=0.6,  # fraction of a lane's own y extent (counted from its lowest point) used for the line fit
    min_pts=6,
    min_span_px=30.0,
    angle_min_deg=5.0,
    angle_max_deg=80.0,
    vp_lo=0.25,  # y_vp must lie in [vp_lo*H, vp_hi*H]  (as ego_geometry_indices: 0.25 .. 0.65)
    vp_hi=0.65,
    min_slope_gap=1e-3,
    span_ref=0.25,  # lane span (fraction of H) that gives quality 1
    min_quality=0.2,
    reach_bottom=0.6,  # a candidate lane must reach below this fraction of H
)


def fit_lane_line(pts, p=DEFAULT):
    """x = a*y + b on the lower part of one polyline. Returns (a, b, span_px, y_max) or None."""
    pts = np.asarray(pts, float)
    if pts.ndim != 2 or pts.shape[0] < p["min_pts"]:
        return None
    y = pts[:, 1]
    y0, y1 = y.min(), y.max()
    sel = pts[y >= y1 - p["lower_frac"] * (y1 - y0)]
    if len(sel) < p["min_pts"] or (sel[:, 1].max() - sel[:, 1].min()) < p["min_span_px"]:
        return None
    a, b = np.polyfit(sel[:, 1], sel[:, 0], 1)
    res = sel[:, 0] - (a * sel[:, 1] + b)  # second pass: drop the worst 20 % residuals
    keep = np.abs(res) <= np.quantile(np.abs(res), 0.8) + 1e-9
    if keep.sum() >= p["min_pts"] and np.ptp(sel[keep, 1]) >= p["min_span_px"]:
        a, b = np.polyfit(sel[keep, 1], sel[keep, 0], 1)
    return float(a), float(b), float(sel[:, 1].max() - sel[:, 1].min()), float(y1)


def vp_row(lanes, W, H, p=DEFAULT) -> dict:
    """VP of the ego lanes of ONE frame. Returns dict(ok, y_vp, x_vp, quality, reason). y_vp/x_vp are NaN when not ok."""
    out = dict(ok=False, y_vp=np.nan, x_vp=np.nan, quality=0.0, reason="no_lanes")
    if len(lanes) == 0:
        return out
    cands = []
    for ln in lanes:
        f = fit_lane_line(ln, p)
        if f is None or f[3] < p["reach_bottom"] * H:
            continue
        a, b, span, _ = f
        cands.append((a * (H - 1) + b, a, b, span))
    left = [c for c in cands if c[0] < W / 2 and c[1] < 0]
    right = [c for c in cands if c[0] >= W / 2 and c[1] > 0]
    if not left or not right:
        out["reason"] = "missing_side"
        return out
    L, R = max(left, key=lambda c: c[0]), min(right, key=lambda c: c[0])
    (a1, b1), (a2, b2) = L[1:3], R[1:3]
    ang = np.degrees(np.arctan([abs(a1), abs(a2)]))
    if ang.min() < p["angle_min_deg"] or ang.max() > p["angle_max_deg"]:
        out["reason"] = "angle"
        return out
    if a2 - a1 <= p["min_slope_gap"]:
        out["reason"] = "parallel"
        return out
    y_vp = (b1 - b2) / (a2 - a1)
    x_vp = a1 * y_vp + b1
    q = float(min(1.0, min(L[3], R[3]) / (p["span_ref"] * H)))
    out.update(y_vp=float(y_vp), x_vp=float(x_vp), quality=q)
    if not (p["vp_lo"] * H <= y_vp <= p["vp_hi"] * H):
        out["reason"] = "vp_band"
        return out
    if q < p["min_quality"]:
        out["reason"] = "quality"
        return out
    out.update(ok=True, reason="ok")
    return out


def camera_bias(y_vp, cy) -> float:
    """Median of (y_vp - cy) over the valid frames of one camera (NaN entries ignored); 0 when there are none."""
    d = np.asarray(y_vp, float) - np.asarray(cy, float)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else 0.0


class HorizonTracker:
    """Temporal median of the VP row over one sequence (call `update` once per frame, in time order)."""

    def __init__(self, window=9, max_age=15):
        self.win = deque(maxlen=window)
        self.max_age = max_age
        self.age = 10**9
        self.n_fallback = 0
        self.n = 0

    def update(self, y_vp):
        """y_vp: float (valid VP row of this frame) or None/NaN. Returns the filtered horizon row or NaN (fallback to cy)."""
        self.n += 1
        if y_vp is not None and np.isfinite(y_vp):
            self.win.append(float(y_vp))
            self.age = 0
        else:
            self.age += 1
        if self.win and self.age <= self.max_age:
            return float(np.median(self.win))
        self.n_fallback += 1
        return float("nan")

    @property
    def fallback_rate(self):
        return self.n_fallback / max(self.n, 1)
