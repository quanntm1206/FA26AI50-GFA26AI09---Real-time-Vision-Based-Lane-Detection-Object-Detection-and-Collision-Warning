"""Pure ground-truth geometry for the oncoming / VN-mix CARLA capture (amendment 53 step 3).

No CARLA import. World frame, metres, seconds, degrees. Actor states are dicts with keys
``x, y, yaw_deg, vx, vy, extent_x, extent_y`` (extents are bounding-box half sizes, as in CARLA).
Footprints keep their yaw fixed during extrapolation (constant velocity, no rotation).
"""
from __future__ import annotations

import math

_EPS = 1e-9
TTC_HORIZON_S = 10.0


def footprint(x: float, y: float, yaw_deg: float, ex: float, ey: float) -> list[list[float]]:
    """Corners (4x2) of a rectangle centred at (x, y), half sizes ex (along yaw) and ey (across)."""
    c = math.cos(math.radians(yaw_deg))
    s = math.sin(math.radians(yaw_deg))
    corners = []
    for lx, ly in ((ex, ey), (ex, -ey), (-ex, -ey), (-ex, ey)):
        corners.append([x + lx * c - ly * s, y + lx * s + ly * c])
    return corners


def _axes(poly):
    axes = []
    for i in range(2):
        ex = poly[i + 1][0] - poly[i][0]
        ey = poly[i + 1][1] - poly[i][1]
        n = math.hypot(ex, ey)
        if n < _EPS:
            continue
        axes.append((-ey / n, ex / n))
    return axes


def _project(poly, axis):
    vals = [p[0] * axis[0] + p[1] * axis[1] for p in poly]
    return min(vals), max(vals)


def overlap(poly_a, poly_b) -> bool:
    """Separating-axis test for two rectangles. Touching edges do not count as overlap."""
    for axis in _axes(poly_a) + _axes(poly_b):
        a_min, a_max = _project(poly_a, axis)
        b_min, b_max = _project(poly_b, axis)
        if a_max <= b_min + _EPS or b_max <= a_min + _EPS:
            return False
    return True


def _poly_at(actor: dict, t: float):
    return footprint(
        actor["x"] + actor["vx"] * t,
        actor["y"] + actor["vy"] * t,
        actor["yaw_deg"],
        actor["extent_x"],
        actor["extent_y"],
    )


def _overlap_at(ego: dict, other: dict, t: float) -> bool:
    return overlap(_poly_at(ego, t), _poly_at(other, t))


def _first_overlap(ego: dict, other: dict, horizon_s: float, dt: float):
    """First time in [0, horizon_s] at which the extrapolated footprints overlap, or None.

    The grid step is dt; the crossing inside the first overlapping step is refined by bisection (1 ms).
    """
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if _overlap_at(ego, other, 0.0):
        return 0.0
    n = int(math.floor(horizon_s / dt + 1e-9))
    prev = 0.0
    for k in range(1, n + 1):
        t = k * dt
        if _overlap_at(ego, other, t):
            lo, hi = prev, t
            while hi - lo > 1e-3:
                mid = 0.5 * (lo + hi)
                if _overlap_at(ego, other, mid):
                    hi = mid
                else:
                    lo = mid
            return hi
        prev = t
    return None


def threat_at(ego: dict, other: dict, horizon_s: float = 3.0, dt: float = 0.1):
    """(threat, t_first_overlap): constant-velocity extrapolation, overlap within horizon_s."""
    t = _first_overlap(ego, other, horizon_s, dt)
    return (t is not None), t


def ttc_geom(ego: dict, other: dict) -> float:
    """Geometric time to first footprint overlap (constant velocity), inf if none within 10 s."""
    t = _first_overlap(ego, other, TTC_HORIZON_S, 0.05)
    return math.inf if t is None else t
