# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv3/fast_marking.py
"""Lane RV3 H2: exact runtime re-implementations of frozen RV2 marking steps (no behaviour change).

``decide_and_paint`` = ``rv2.marking_v5.frame_decision_c2(..., track=True)`` and ``rv2.c10.paint_fraction`` in ONE tracked
pass: both walk the same rows with the same window re-centring, so the paint fraction is painted rows / evidence rows of
that pass. ``strip_s1_fast`` = the S1-wide strip of ``rv2.marking_v5.cmd_sample`` with the 101x51 projection and pixel
lookups vectorised. Equality with the reference implementations is enforced by tests/lane/rv3 and by the H2 benchmark.
"""
from __future__ import annotations

import math

import numpy as np

from adas_baselines.lane.rv2 import marking_v5 as V

M4 = V.M4
XS = V.XS
HALF = V.HALF
OFFS_W = np.round(np.arange(-0.75, 0.75 + 1e-9, 0.03), 3)


def decide_and_paint(g, yl, st, x_max, prm):
    """-> (decision dict identical to frame_decision_c2(track=True), paint fraction identical to c10.paint_fraction)."""
    if st != "ok":
        return {"type": None, "reason": st}, (None if not np.isfinite(x_max) else _paint_only(g, x_max, prm))
    n_rows = len(XS)
    mid = g.shape[1] // 2
    c = mid
    c_lo, c_hi = max(HALF, mid - 10), min(g.shape[1] - 1 - HALF, mid + 10)
    painted = np.zeros(n_rows, bool)
    evidence = np.zeros(n_rows, bool)
    left = np.zeros(n_rows, bool)
    right = np.zeros(n_rows, bool)
    two = 0
    cl = cr = None
    ypx = npx = 0
    for i, x in enumerate(XS):
        if not np.isfinite(x_max) or x > x_max:
            continue
        w0 = c - HALF
        stripes = V.detect_row(g[i, w0:w0 + 2 * HALF + 1], prm)
        if stripes is None:
            continue
        evidence[i] = True
        if not stripes:
            continue
        shift = (c - mid) * 0.03
        main = max(stripes, key=lambda s: s[0])
        painted[i] = True
        ypx += int(yl[i, w0 + main[2]:w0 + main[3] + 1].sum()); npx += main[3] - main[2] + 1
        second = [s for s in stripes if s is not main and s[0] >= prm["rho"] * main[0] and 0.10 <= abs(s[1] - main[1]) <= 0.45]
        target = main[1]
        if second:
            s2 = max(second, key=lambda s: s[0])
            target = 0.5 * (main[1] + s2[1])
            a, b = sorted((main[1] + shift, s2[1] + shift))
            two += 1
            left[i] = right[i] = True
            cl = a if cl is None else 0.8 * cl + 0.2 * a
            cr = b if cr is None else 0.8 * cr + 0.2 * b
        elif cl is not None and cr is not None:
            if abs(main[1] + shift - cl) <= abs(main[1] + shift - cr):
                left[i] = True
            else:
                right[i] = True
        c = int(np.clip(c + np.clip(round(target / 0.03), -1, 1), c_lo, c_hi))
    n_ev = int(evidence.sum())
    frac = (int(painted.sum()) / n_ev) if (np.isfinite(x_max) and n_ev) else None
    if evidence.sum() * 0.2 < 10.0:
        return {"type": None, "reason": "SHORT_EVIDENCE"}, frac
    if not painted.any():
        return {"type": None, "reason": "NO_PAINT"}, frac
    ev = evidence
    mult = "double" if two >= prm["double_frac"] * painted.sum() else "single"
    if mult == "double":
        tl, tr = V.run_type_v5(left[ev], prm), V.run_type_v5(right[ev], prm)
        if tl is None or tr is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS"}, frac
        t = tl if tl == tr else "mixed"
    else:
        t = V.run_type_v5(painted[ev], prm)
        if t is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS"}, frac
    color = "yellow" if npx and ypx / npx >= 0.4 else "white"
    return {"type": t, "multiplicity": mult, "color": color, "frac": float(painted[ev].mean()), "reason": None}, frac


def _paint_only(g, x_max, prm):
    from adas_baselines.lane.rv2 import c10
    return c10.paint_fraction(g, x_max, prm)


def _project_vec(x, y):
    p = math.radians(M4.PITCH)
    fwd0, fwd2 = math.cos(p), math.sin(p)
    up0, up2 = -math.sin(p), math.cos(p)
    d0, d2 = x - M4.CX, -M4.CZ
    xc = d0 * fwd0 + d2 * fwd2
    zc = d0 * up0 + d2 * up2
    ok = xc > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        return M4.W / 2 + M4.F * y / xc, M4.H / 2 - M4.F * zc / xc, ok


def strip_s1_fast(gray, hsv, lanes, tracker, ts):
    """-> (gray strip, yellow mask, status, (x_obs_min, x_obs_max)) identical to the S1-wide sampler (cmd_sample --strip S1 --half 0.75)."""
    cands = []
    for lane in lanes:
        c = M4.lane_ground_fit(lane)
        if c is None:
            continue
        gp = M4._ground(lane)
        y = M4.G.wheel_y(gp, M4.GEOMETRY_MODE)
        if y is None:
            continue
        xs = [q[0] for q in gp if 3.0 <= q[0] <= 40.0]
        cands.append((y, c, (min(xs), max(xs)) if xs else (np.nan, np.nan), sorted(q for q in gp if 3.0 <= q[0] <= 40.0)))
    y = tracker.update([v for v, _, _, _ in cands], ts)
    shape = (len(XS), len(OFFS_W))
    if y is None:
        return np.full(shape, np.nan, np.float32), np.zeros(shape, bool), "IDENTITY_LOST", (np.nan, np.nan)
    coef, xr, gpts = next((c, q, gp) for v, c, q, gp in cands if v == y)
    gx = np.array([q[0] for q in gpts]); gy = np.array([q[1] for q in gpts])
    xs = XS.astype(float)
    yc = np.polyval(coef, xs) if len(gx) < 2 else np.interp(xs, gx, gy)
    X = np.broadcast_to(xs[:, None], shape)
    Y = yc[:, None] + OFFS_W[None, :]
    u, v, ok = _project_vec(X, Y)
    ui = np.where(ok, np.round(u), -1).astype(np.int64)
    vi = np.where(ok, np.round(v), -1).astype(np.int64)
    inside = ok & (ui >= 0) & (ui < M4.W) & (vi >= 0) & (vi < M4.H)
    g = np.full(shape, np.nan, np.float32)
    g[inside] = gray[vi[inside], ui[inside]]
    hh = hsv[vi[inside], ui[inside], 0]
    ss = hsv[vi[inside], ui[inside], 1]
    yl = np.zeros(shape, bool)
    yl[inside] = (hh >= 15) & (hh <= 35) & (ss >= 10)
    return g, yl, "ok", xr
