"""amendment 65: ground-truth helpers of the imminent-collision CARLA captures (pure functions, no I/O).

Rows are the dicts of <capture>/frames.jsonl (10 Hz): t_s, gt_speed_mps, lead_speed_mps, gt_gap_m (to the hazard), scenario and, when
present, hazard_inpath (bool) and hazard_cam ([x_fwd, y_left, z_up] m of the hazard centre in the camera frame).
"""
from __future__ import annotations

import math

PED_SCENARIOS = {"PED", "PED_OBS"}
CLOSING_MIN_MPS = 0.5
FALLBACK_VISIBLE_GAP_M = 80.0
WARNABLE_MIN_S = 2.0


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


CRASH_GAP_M = 0.5  # addendum 65b: crash = collision sensor OR GT gap <= 0.5 m (crash study convention; capture stops there)


def t_collision(meta: dict | None, rows: list[dict]) -> float | None:
    """Crash time: meta collision_t_s, else the first row with gt_gap_m <= 0.5 m, else the last row t_s when meta says
    collision, else None."""
    meta = meta or {}
    t = _num(meta.get("collision_t_s"))
    if t is not None:
        return t
    for r in rows:
        g = _num(r.get("gt_gap_m"))
        ped = r.get("scenario") in PED_SCENARIOS
        if g is not None and g <= CRASH_GAP_M and (not ped or r.get("hazard_inpath") or r.get("ped_in_path")):
            return _num(r.get("t_s"))
    mg = _num(meta.get("min_gap_m"))
    if (meta.get("collision") or (mg is not None and mg <= CRASH_GAP_M)) and rows:
        # the capture stops at the 20 Hz tick where gap <= 0.5 m; the last 10 Hz row is <= 0.1 s before it
        return _num(rows[-1].get("t_s"))
    return None


def crashed(meta: dict | None, rows: list[dict]) -> bool:
    """addendum 65b: collision sensor fired or GT gap (10 Hz rows, or the 20 Hz meta min_gap_m) reached <= 0.5 m."""
    return t_collision(meta, rows) is not None


def gt_ttc(row: dict) -> float | None:
    """Vehicles: gap / (ego - hazard speed) when closing > 0.5 m/s. PED / PED_OBS: gap / ego speed while hazard_inpath."""
    gap, ego = _num(row.get("gt_gap_m")), _num(row.get("gt_speed_mps"))
    if gap is None or ego is None or gap < 0:
        return None
    if row.get("scenario") in PED_SCENARIOS:
        return gap / ego if row.get("hazard_inpath") and ego > CLOSING_MIN_MPS else None
    lead = _num(row.get("lead_speed_mps"))
    if lead is None:
        return None
    closing = ego - lead
    return gap / closing if closing > CLOSING_MIN_MPS else None


def in_image(hazard_cam, fx: float = 640.0, cx: float = 640.0, cy: float = 360.0, w: int = 1280, h: int = 720) -> bool:
    """True when x_fwd > 1 and the pinhole projection of the centre (u = cx - fx*y_left/x, v = cy - fx*z_up/x) is inside the image."""
    if hazard_cam is None or len(hazard_cam) < 3:
        return False
    x, y, z = (_num(v) for v in hazard_cam[:3])
    if x is None or y is None or z is None or x <= 1.0:
        return False
    u = cx - fx * y / x
    v = cy - fx * z / x
    return 0.0 <= u < w and 0.0 <= v < h


LBRAKE_SCENARIOS = {"CCRb", "MOTOb"}


def t_visible(rows: list[dict]) -> float | None:
    """Threat start (addendum 65b): the first visible in-path frame; for CCRb / MOTOb not before the lead starts braking
    (first row with phase == "brake")."""
    if rows and rows[0].get("scenario") in PED_SCENARIOS and any(r.get("phase") == "cross" for r in rows):
        # addendum 65c: a walker is a threat from the moment it starts crossing (phase cross) while in the image
        for r in rows:
            if r.get("phase") == "cross" and (r.get("hazard_cam") is None or in_image(r.get("hazard_cam"))):
                return _num(r.get("t_s"))
        return None
    t = _t_visible_raw(rows)
    if t is not None and rows and rows[0].get("scenario") in LBRAKE_SCENARIOS:
        tb = next((_num(r.get("t_s")) for r in rows if r.get("phase") == "brake"), None)
        if tb is not None:
            t = max(t, tb)
    return t


def _t_visible_raw(rows: list[dict]) -> float | None:
    """First t_s with hazard_inpath and the hazard in the image; without the fields: first row with gap <= 80 m."""
    if any(r.get("hazard_inpath") is not None or r.get("hazard_cam") is not None for r in rows):
        for r in rows:
            if r.get("hazard_inpath") and in_image(r.get("hazard_cam")):
                return _num(r.get("t_s"))
        return None
    for r in rows:
        g = _num(r.get("gt_gap_m"))
        if g is not None and g <= FALLBACK_VISIBLE_GAP_M:
            return _num(r.get("t_s"))
    return None


def warnable(t_c: float | None, t_vis: float | None) -> bool:
    """t_c - t_vis >= 2.0 s (both known)."""
    return t_c is not None and t_vis is not None and (t_c - t_vis) >= WARNABLE_MIN_S - 1e-9
