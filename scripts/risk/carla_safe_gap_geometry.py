"""Pure CARLA safe-gap geometry helpers (no CARLA import; offline research only).

Coordinate convention (CARLA / Unreal left-handed): x forward, y right, yaw degrees
clockwise from +x when seen from above.
"""
from __future__ import annotations

import math

import numpy as np


def bumper_gap_m(
    ego_xyz: list[float] | tuple[float, float, float],
    ego_yaw_deg: float,
    ego_extent_xyz: list[float] | tuple[float, float, float],
    lead_xyz: list[float] | tuple[float, float, float],
    lead_yaw_deg: float,
    lead_extent_xyz: list[float] | tuple[float, float, float],
) -> float:
    """Gap from ego front bumper to nearest lead bottom-box corner along ego forward axis."""
    ex, ey, _ez = (float(v) for v in lead_extent_xyz)
    local_corners = (
        (ex, ey),
        (ex, -ey),
        (-ex, ey),
        (-ex, -ey),
    )
    yaw = math.radians(float(lead_yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    lx0, ly0, _lz0 = (float(v) for v in lead_xyz)
    corners_xy = []
    for lx, ly in local_corners:
        # local (+x forward, +y right) -> world; yaw clockwise from +x
        wx = lx0 + lx * c - ly * s
        wy = ly0 + lx * s + ly * c
        corners_xy.append((wx, wy))

    ego_yaw = math.radians(float(ego_yaw_deg))
    fx, fy = math.cos(ego_yaw), math.sin(ego_yaw)
    ex0, ey0, _ez0 = (float(v) for v in ego_xyz)
    projs = []
    for wx, wy in corners_xy:
        projs.append((wx - ex0) * fx + (wy - ey0) * fy)
    return float(min(projs) - float(ego_extent_xyz[0]))


def _interp_speed(t: float, t_s: list[float], v_mps: list[float]) -> float | None:
    if not t_s:
        return None
    if t < t_s[0]:
        return None
    if t > t_s[-1]:
        # clamp to last sample for lookback beyond end? protocol: linear interp within data
        if t == t_s[-1]:
            return float(v_mps[-1])
        # beyond end: extrapolate None — treat as last value only if exactly at end
        return float(np.interp(t, t_s, v_mps)) if t <= t_s[-1] else float(v_mps[-1])
    return float(np.interp(t, t_s, v_mps))


def sim_gps_series(
    t_s: list[float],
    v_mps: list[float],
    rate_hz: float,
    latency_s: float,
    sigma_mps: float,
    seed: int,
) -> list[float | None]:
    if not t_s:
        return []
    rng = np.random.default_rng(int(seed))
    t_arr = [float(x) for x in t_s]
    v_arr = [float(x) for x in v_mps]
    max_t = max(t_arr)
    n_fixes = int(math.floor(max_t * float(rate_hz))) + 1
    fix_times: list[float] = []
    fix_vals: list[float | None] = []
    for k in range(n_fixes):
        ft = k / float(rate_hz)
        sample_t = ft - float(latency_s)
        gt = _interp_speed(sample_t, t_arr, v_arr)
        if gt is None:
            fix_vals.append(None)
        else:
            fix_vals.append(float(gt + rng.normal(0.0, float(sigma_mps))))
        fix_times.append(ft)

    out: list[float | None] = []
    for t in t_arr:
        # last fix with fix_time <= t
        idx = None
        for i, ft in enumerate(fix_times):
            if ft <= t:
                idx = i
            else:
                break
        if idx is None:
            out.append(None)
        else:
            out.append(fix_vals[idx])
    return out


def road_fraction(sem_tags: np.ndarray) -> float:
    arr = np.asarray(sem_tags)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr == 1))
