"""Straight-segment finder, corridor obstacles, start_segments mapping (no CARLA)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_PURE = _REPO / "scripts/risk/carla_segment_pure.py"
_FCW = _REPO / "scripts/risk/carla_fcw_capture.py"


def _load(path: Path, name: str):
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pure():
    return _load(_PURE, "carla_segment_pure")


@pytest.fixture(scope="module")
def fcw():
    return _load(_FCW, "carla_fcw_capture")


def _chain_straight(pure, n: int = 300, step: float = 1.0, yaw: float = 10.0, width: float = 3.5):
    out = []
    for i in range(n):
        out.append(
            pure.WaypointSample(
                road_id=1,
                lane_id=-1,
                s=float(i) * step,
                x=float(i) * step,
                y=0.0,
                z=0.0,
                yaw_deg=yaw,
                lane_width=width,
                is_junction=False,
            )
        )
    return out


def test_straight_segment_accepted(pure):
    samples = _chain_straight(pure, 300, step=1.0)
    segs = pure.find_straight_segments(samples, l_req_m=260.0)
    assert len(segs) >= 1
    assert segs[0]["length_m"] >= 260.0 - 1e-6
    assert segs[0]["max_yaw_dev_deg"] <= 2.0 + 1e-9


def test_gentle_curve_3deg_rejected(pure):
    """3 deg total curve over the length: yaw drifts past 2 deg from start."""
    samples = []
    n = 300
    for i in range(n):
        yaw = 0.0 + 3.0 * (i / (n - 1))
        samples.append(
            pure.WaypointSample(
                road_id=2,
                lane_id=-1,
                s=float(i),
                x=float(i),
                y=0.0,
                z=0.0,
                yaw_deg=yaw,
                lane_width=3.5,
                is_junction=False,
            )
        )
    segs = pure.find_straight_segments(samples, l_req_m=260.0, max_yaw_dev_deg=2.0)
    assert segs == []


def test_junction_split(pure):
    samples = _chain_straight(pure, 150, step=1.0)
    junc = pure.WaypointSample(
        road_id=1, lane_id=-1, s=150.0, x=150.0, y=0.0, z=0.0,
        yaw_deg=10.0, lane_width=3.5, is_junction=True,
    )
    tail = []
    for i in range(151, 400):
        tail.append(
            pure.WaypointSample(
                road_id=1, lane_id=-1, s=float(i), x=float(i), y=0.0, z=0.0,
                yaw_deg=10.0, lane_width=3.5, is_junction=False,
            )
        )
    segs = pure.find_straight_segments(samples + [junc] + tail, l_req_m=260.0)
    assert all(s["length_m"] >= 260.0 - 1e-6 for s in segs)
    for s in segs:
        assert not (s["s_start"] < 150.0 < s["s_end"])


def test_junction_allows_long_side(pure):
    head = [
        pure.WaypointSample(
            road_id=3, lane_id=-2, s=float(i), x=float(i), y=0.0, z=0.0,
            yaw_deg=0.0, lane_width=3.5, is_junction=False,
        )
        for i in range(50)
    ]
    junc = pure.WaypointSample(
        road_id=3, lane_id=-2, s=50.0, x=50.0, y=0.0, z=0.0,
        yaw_deg=0.0, lane_width=3.5, is_junction=True,
    )
    tail = [
        pure.WaypointSample(
            road_id=3, lane_id=-2, s=float(i), x=float(i), y=0.0, z=0.0,
            yaw_deg=0.0, lane_width=3.5, is_junction=False,
        )
        for i in range(51, 51 + 280)
    ]
    segs = pure.find_straight_segments(head + [junc] + tail, l_req_m=260.0)
    assert len(segs) == 1
    assert segs[0]["s_start"] >= 51.0 - 1e-6


def test_corridor_obstacle_intersection(pure):
    centerline = [(float(i), 0.0) for i in range(0, 100, 5)]
    yaws = [0.0] * len(centerline)
    # obstacle sitting on the lane centre
    assert pure.corridor_intersects_obstacle(
        centerline, yaws, lane_half_width_m=1.75, lateral_margin_m=1.0,
        obstacle_center_xy=(50.0, 0.0),
        obstacle_extent_xy=(2.0, 2.0),
        obstacle_yaw_deg=0.0,
    )
    # far to the side
    assert not pure.corridor_intersects_obstacle(
        centerline, yaws, lane_half_width_m=1.75, lateral_margin_m=1.0,
        obstacle_center_xy=(50.0, 20.0),
        obstacle_extent_xy=(1.0, 1.0),
        obstacle_yaw_deg=0.0,
    )


def test_road_frac_bottom_third_ignores_terrain(pure):
    # 30 rows: bottom 10 are the bottom third
    tags = np.full((30, 20), 10, dtype=np.uint8)  # Terrain
    tags[20:, :] = 1  # Road in bottom third
    assert pure.road_roadline_fraction_bottom_third(tags) == pytest.approx(1.0)
    tags[20:, :] = 24  # RoadLine
    assert pure.road_roadline_fraction_bottom_third(tags) == pytest.approx(1.0)
    tags[20:, :10] = 10
    assert pure.road_roadline_fraction_bottom_third(tags) == pytest.approx(0.5)


def test_start_segments_episode_mapping(pure, fcw):
    segs = [
        {"segment_id": "a", "road_id": 1, "lane_id": -1, "s_start": 0.0},
        {"segment_id": "b", "road_id": 1, "lane_id": -2, "s_start": 10.0},
        {"segment_id": "c", "road_id": 2, "lane_id": -1, "s_start": 0.0},
    ]
    assert pure.select_start_segment(segs, 0)["segment_id"] == "a"
    assert pure.select_start_segment(segs, 1)["segment_id"] == "b"
    assert pure.select_start_segment(segs, 2)["segment_id"] == "c"
    assert pure.select_start_segment(segs, 3)["segment_id"] == "a"
    assert pure.episode_segment_index(5, 3) == 2
    assert pure.ego_start_offset_m(segs[0]) == pytest.approx(30.0)
    # fcw exports the same helper
    assert fcw.select_start_segment(segs, 4)["segment_id"] == "b"


def test_yaw_diff_wrap(pure):
    assert pure.yaw_diff_deg(179.0, -179.0) == pytest.approx(2.0)
    assert pure.yaw_diff_deg(10.0, 12.0) == pytest.approx(2.0)
