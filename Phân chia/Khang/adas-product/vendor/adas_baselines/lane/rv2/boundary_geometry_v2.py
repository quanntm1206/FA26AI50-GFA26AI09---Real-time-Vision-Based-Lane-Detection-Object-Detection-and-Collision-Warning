# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/boundary_geometry_v2.py
"""Round-3 boundary estimation candidates (round3_protocol_v1.json). Input: ground points (x fwd, y RIGHT) in metres."""
# Vendored by scripts/lane/vendor_rv2.py from di_round4_20261002/boundary_geometry_v2.py (sha256 8109a6092056532f7a99734152b2fb4dc8d638e4c3367eee0cb3db50b92d3203).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import numpy as np

WHEEL_X = 1.25


def _fit(x, y, w=None):
    deg = 2 if len(x) >= 6 else 1
    return np.polyfit(x, y, deg, w=w)


def wheel_y(pts, mode: str, max_rmse_m: float | None = None):
    """Lateral boundary position (m, RIGHT +) at the front-wheel line, or None if the fit is unusable."""
    g = np.asarray(pts, float)
    if len(g) < 3:
        return None
    if mode == "G0":                                   # round-2 behaviour
        sel = (g[:, 0] >= 3) & (g[:, 0] <= 40)
        w = None
    elif mode == "G1":                                 # near-field weighted (sigma ~ x)
        sel = (g[:, 0] >= 3) & (g[:, 0] <= 40)
        w = 1.0 / np.maximum(g[sel, 0], 3.0)
    elif mode in ("G2", "G3"):                         # near window, fallback to G1 if too few points
        sel = (g[:, 0] >= 3) & (g[:, 0] <= 15)
        w = None
        if sel.sum() < 6:
            return wheel_y(pts, "G1", max_rmse_m)
    else:
        raise ValueError(mode)
    x, y = g[sel, 0], g[sel, 1]
    if len(x) < 3 or np.ptp(x) < 1e-6:
        return None
    c = _fit(x, y, w)
    if max_rmse_m is not None and float(np.sqrt(np.mean((np.polyval(c, x) - y) ** 2))) > max_rmse_m:
        return None
    return float(np.polyval(c, WHEEL_X))


def merge_double(ys, tol: float = 0.45):
    """Merge candidates closer than tol (two stripes of a double line) into their centre."""
    ys = sorted(float(v) for v in ys)
    if not ys:
        return []
    out, grp = [], [ys[0]]
    for v in ys[1:]:
        if v - grp[-1] <= tol:
            grp.append(v)
        else:
            out.append(round(sum(grp) / len(grp), 4))
            grp = [v]
    out.append(round(sum(grp) / len(grp), 4))
    return out


def candidates(ground_lanes, mode: str):
    """ground_lanes: list of per-lane ground point lists -> list of wheel-line y candidates for the tracker."""
    if mode == "G3":
        ys = [wheel_y(p, "G3", max_rmse_m=0.15) for p in ground_lanes]
        return merge_double([y for y in ys if y is not None])
    return [y for y in (wheel_y(p, mode) for p in ground_lanes) if y is not None]
