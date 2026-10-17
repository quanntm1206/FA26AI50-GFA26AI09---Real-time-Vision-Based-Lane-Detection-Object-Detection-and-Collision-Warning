"""Pure helpers for straight-lane segment discovery and corridor checks (no CARLA)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


ROAD_TAG = 1
ROADLINE_TAG = 24
TERRAIN_TAG = 10  # must not count toward road mesh fraction

DEFAULT_L_REQ_M = 260.0
DEFAULT_MAX_YAW_DEV_DEG = 2.0
DEFAULT_MIN_LANE_WIDTH_M = 3.2
DEFAULT_EGO_START_OFFSET_M = 30.0
DEFAULT_CORRIDOR_LATERAL_MARGIN_M = 1.0


@dataclass(frozen=True)
class WaypointSample:
    road_id: int
    lane_id: int
    s: float
    x: float
    y: float
    z: float
    yaw_deg: float
    lane_width: float
    is_junction: bool
    lane_type: str = "Driving"


def yaw_diff_deg(a: float, b: float) -> float:
    """Absolute smallest yaw difference in degrees."""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return abs(d)


def road_roadline_fraction_bottom_third(sem_tags) -> float:
    """Fraction of bottom-third pixels that are Road(1) or RoadLine(24).

    Terrain(10) does not count.
    """
    import numpy as np

    arr = np.asarray(sem_tags)
    if arr.size == 0:
        return 0.0
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    h = int(arr.shape[0])
    if h <= 0:
        return 0.0
    bottom = arr[(2 * h) // 3 :, :]
    if bottom.size == 0:
        return 0.0
    mask = (bottom == ROAD_TAG) | (bottom == ROADLINE_TAG)
    return float(mask.mean())


def episode_segment_index(episode_idx: int, n_segments: int) -> int:
    if n_segments <= 0:
        raise ValueError("n_segments must be positive")
    return int(episode_idx) % int(n_segments)


def ego_start_offset_m(segment: dict, offset_m: float = DEFAULT_EGO_START_OFFSET_M) -> float:
    """Longitudinal offset from segment start used as ego spawn (default +30 m)."""
    return float(offset_m)


def select_start_segment(start_segments: Sequence[dict], episode_idx: int) -> dict:
    return start_segments[episode_segment_index(episode_idx, len(start_segments))]


def _is_driving(lane_type: str) -> bool:
    return str(lane_type).endswith("Driving")


def split_lane_chains(samples: Sequence[WaypointSample]) -> list[list[WaypointSample]]:
    """Split a lane polyline at junctions; drop non-Driving samples."""
    chains: list[list[WaypointSample]] = []
    cur: list[WaypointSample] = []
    for wp in samples:
        if wp.is_junction or not _is_driving(wp.lane_type):
            if cur:
                chains.append(cur)
                cur = []
            continue
        cur.append(wp)
    if cur:
        chains.append(cur)
    return chains


def _cum_length_m(chain: Sequence[WaypointSample]) -> list[float]:
    out = [0.0]
    for i in range(1, len(chain)):
        dx = float(chain[i].x) - float(chain[i - 1].x)
        dy = float(chain[i].y) - float(chain[i - 1].y)
        out.append(out[-1] + math.hypot(dx, dy))
    return out


def find_straight_segments(
    samples: Sequence[WaypointSample],
    l_req_m: float = DEFAULT_L_REQ_M,
    max_yaw_dev_deg: float = DEFAULT_MAX_YAW_DEV_DEG,
    min_lane_width_m: float = DEFAULT_MIN_LANE_WIDTH_M,
) -> list[dict]:
    """Find maximal straight sub-segments on synthetic / pre-walked lane samples.

    Constraint: |yaw - yaw_start| <= max_yaw_dev_deg for every sample in the
    sub-segment; length >= l_req_m; lane_width >= min_lane_width_m; Driving;
    junctions split chains.
    """
    segments: list[dict] = []
    for chain in split_lane_chains(samples):
        if len(chain) < 2:
            continue
        cum = _cum_length_m(chain)
        start = 0
        n = len(chain)
        while start < n - 1:
            if float(chain[start].lane_width) < float(min_lane_width_m):
                start += 1
                continue
            yaw0 = float(chain[start].yaw_deg)
            end = start
            max_dev = 0.0
            for k in range(start + 1, n):
                if float(chain[k].lane_width) < float(min_lane_width_m):
                    break
                dev = yaw_diff_deg(chain[k].yaw_deg, yaw0)
                if dev > float(max_yaw_dev_deg) + 1e-12:
                    break
                end = k
                if dev > max_dev:
                    max_dev = dev
            length = float(cum[end] - cum[start])
            if length + 1e-9 >= float(l_req_m) and end > start:
                a, b = chain[start], chain[end]
                segments.append({
                    "road_id": int(a.road_id),
                    "lane_id": int(a.lane_id),
                    "s_start": float(a.s),
                    "s_end": float(b.s),
                    "length_m": length,
                    "start": {
                        "x": float(a.x),
                        "y": float(a.y),
                        "z": float(a.z),
                        "yaw": float(a.yaw_deg),
                    },
                    "end": {
                        "x": float(b.x),
                        "y": float(b.y),
                        "z": float(b.z),
                        "yaw": float(b.yaw_deg),
                    },
                    "max_yaw_dev_deg": float(max_dev),
                    "lane_width_m": float(min(float(p.lane_width) for p in chain[start : end + 1])),
                    "_samples": chain[start : end + 1],
                })
                start = end
                if start == end:
                    start += 1
            else:
                start += 1
    segments.sort(key=lambda s: (s["road_id"], s["lane_id"], s["s_start"]))
    return segments


def _obb_corners(cx: float, cy: float, ex: float, ey: float, yaw_deg: float) -> list[tuple[float, float]]:
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    local = ((ex, ey), (ex, -ey), (-ex, -ey), (-ex, ey))
    out = []
    for lx, ly in local:
        out.append((cx + lx * c - ly * s, cy + lx * s + ly * c))
    return out


def _project(pts: Sequence[tuple[float, float]], axis: tuple[float, float]) -> tuple[float, float]:
    ax, ay = axis
    vals = [p[0] * ax + p[1] * ay for p in pts]
    return min(vals), max(vals)


def _axes_from_corners(corners: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    axes = []
    for i in range(4):
        x0, y0 = corners[i]
        x1, y1 = corners[(i + 1) % 4]
        dx, dy = x1 - x0, y1 - y0
        # outward normal
        nx, ny = -dy, dx
        n = math.hypot(nx, ny)
        if n < 1e-12:
            continue
        axes.append((nx / n, ny / n))
    return axes


def oriented_rects_intersect(
    c1: tuple[float, float],
    e1: tuple[float, float],
    yaw1_deg: float,
    c2: tuple[float, float],
    e2: tuple[float, float],
    yaw2_deg: float,
) -> bool:
    """2D SAT intersection of two oriented rectangles (center, half-extents, yaw deg)."""
    corners1 = _obb_corners(c1[0], c1[1], e1[0], e1[1], yaw1_deg)
    corners2 = _obb_corners(c2[0], c2[1], e2[0], e2[1], yaw2_deg)
    for axis in _axes_from_corners(corners1) + _axes_from_corners(corners2):
        a0, a1 = _project(corners1, axis)
        b0, b1 = _project(corners2, axis)
        if a1 < b0 - 1e-9 or b1 < a0 - 1e-9:
            return False
    return True


def corridor_intersects_obstacle(
    centerline_xy: Sequence[tuple[float, float]],
    centerline_yaw_deg: Sequence[float],
    lane_half_width_m: float,
    lateral_margin_m: float = DEFAULT_CORRIDOR_LATERAL_MARGIN_M,
    obstacle_center_xy: tuple[float, float] = (0.0, 0.0),
    obstacle_extent_xy: tuple[float, float] = (0.0, 0.0),
    obstacle_yaw_deg: float = 0.0,
    step_m: float = 5.0,
) -> bool:
    """True if obstacle OBB intersects the lane corridor (half-width + margin).

    Corridor approximated as overlapping oriented rectangles along the centreline.
    """
    if len(centerline_xy) < 2:
        return False
    half_w = float(lane_half_width_m) + float(lateral_margin_m)
    # accumulate distance to sample every step_m
    acc = 0.0
    last_sample_acc = -float(step_m)
    for i in range(len(centerline_xy) - 1):
        x0, y0 = centerline_xy[i]
        x1, y1 = centerline_xy[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        yaw = float(centerline_yaw_deg[i])
        if acc - last_sample_acc + 1e-9 >= float(step_m) or i == 0:
            # rectangle covering this step: length ~step, width 2*half_w
            mid_x = 0.5 * (x0 + x1) if seg_len > 1e-9 else x0
            mid_y = 0.5 * (y0 + y1) if seg_len > 1e-9 else y0
            half_len = max(0.5 * max(seg_len, float(step_m)), 0.5)
            if oriented_rects_intersect(
                (mid_x, mid_y), (half_len, half_w), yaw,
                obstacle_center_xy, obstacle_extent_xy, obstacle_yaw_deg,
            ):
                return True
            last_sample_acc = acc
        acc += seg_len
    return False


def ground_height_variation_per_100m(z_samples: Sequence[float], length_m: float) -> float:
    """(max_z - min_z) scaled to metres per 100 m of segment length."""
    if not z_samples or float(length_m) <= 1e-9:
        return 0.0
    dz = float(max(z_samples) - min(z_samples))
    return dz * 100.0 / float(length_m)


def make_segment_id(road_id: int, lane_id: int, s_start: float) -> str:
    return f"r{int(road_id)}_l{int(lane_id)}_s{float(s_start):.1f}"


def finalize_segment_record(
    cand: dict,
    *,
    has_left: bool,
    has_right: bool,
    road_frac_min: float,
) -> dict:
    return {
        "segment_id": make_segment_id(cand["road_id"], cand["lane_id"], cand["s_start"]),
        "road_id": int(cand["road_id"]),
        "lane_id": int(cand["lane_id"]),
        "s_start": float(cand["s_start"]),
        "s_end": float(cand["s_end"]),
        "length_m": float(cand["length_m"]),
        "start": dict(cand["start"]),
        "has_left": bool(has_left),
        "has_right": bool(has_right),
        "road_frac_min": float(road_frac_min),
        "max_yaw_dev_deg": float(cand["max_yaw_dev_deg"]),
    }


def sort_segments(segments: Iterable[dict]) -> list[dict]:
    return sorted(
        segments,
        key=lambda s: (int(s["road_id"]), int(s["lane_id"]), float(s["s_start"])),
    )
