import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import onc_gt  # noqa: E402


def car(x, y, yaw, vx, vy, ex=2.25, ey=0.9):
    return {"x": x, "y": y, "yaw_deg": yaw, "vx": vx, "vy": vy, "extent_x": ex, "extent_y": ey}


def test_footprint_axis_aligned_and_rotated():
    pts = onc_gt.footprint(10, 5, 0, 2, 1)
    xs = sorted(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    assert xs == pytest.approx([8, 8, 12, 12])
    assert ys == pytest.approx([4, 4, 6, 6])
    rot = onc_gt.footprint(0, 0, 90, 2, 1)  # long axis along +y
    assert max(p[1] for p in rot) == pytest.approx(2)
    assert max(p[0] for p in rot) == pytest.approx(1)


def test_overlap_true_cases():
    a = onc_gt.footprint(0, 0, 0, 2, 1)
    assert onc_gt.overlap(a, onc_gt.footprint(3, 0, 0, 2, 1))
    assert onc_gt.overlap(a, onc_gt.footprint(0, 0, 0, 1, 0.5))  # contained
    assert onc_gt.overlap(a, onc_gt.footprint(1, 1.5, 45, 2, 1))  # rotated, partial


def test_overlap_false_cases():
    a = onc_gt.footprint(0, 0, 0, 2, 1)
    assert not onc_gt.overlap(a, onc_gt.footprint(10, 0, 0, 2, 1))
    assert not onc_gt.overlap(a, onc_gt.footprint(0, 3, 0, 2, 1))
    assert not onc_gt.overlap(a, onc_gt.footprint(4, 0, 0, 2, 1))  # touching edge only
    # rotated box near the corner, not touching
    assert not onc_gt.overlap(onc_gt.footprint(0, 0, 0, 2, 1), onc_gt.footprint(3.3, 2.2, 45, 1.5, 0.3))


def test_head_on_threat_and_first_overlap_time():
    ego = car(0, 0, 0, 10, 0, ex=2, ey=1)
    oth = car(100, 0, 180, -10, 0, ex=2, ey=1)
    # centres close at 20 m/s, overlap starts when distance < 4 m: 100 - 20 t = 4 -> t = 4.8 s
    thr, t = onc_gt.threat_at(ego, oth, horizon_s=6.0)
    assert thr and t == pytest.approx(4.8, abs=0.01)
    assert onc_gt.ttc_geom(ego, oth) == pytest.approx(4.8, abs=0.01)
    thr3, t3 = onc_gt.threat_at(ego, oth)  # default horizon 3 s is too short
    assert not thr3 and t3 is None


def test_already_overlapping_returns_zero():
    thr, t = onc_gt.threat_at(car(0, 0, 0, 5, 0), car(1, 0, 0, 0, 0))
    assert thr and t == 0.0


def test_parallel_passing_at_2m_gap_no_threat():
    # lateral centre distance = 2 m gap + 0.9 + 0.9 half widths
    ego = car(0, 0, 0, 10, 0)
    oth = car(80, 3.8, 180, -10, 0)
    assert onc_gt.threat_at(ego, oth) == (False, None)
    assert onc_gt.threat_at(ego, oth, horizon_s=10.0) == (False, None)
    assert onc_gt.ttc_geom(ego, oth) == math.inf


def test_parallel_passing_with_small_gap_is_threat():
    ego = car(0, 0, 0, 10, 0)
    oth = car(40, 1.5, 180, -10, 0)  # lateral centre distance 1.5 < 1.8
    thr, t = onc_gt.threat_at(ego, oth)
    assert thr and t == pytest.approx((40 - 4.5) / 20, abs=0.01)


def test_crossing_path_timing():
    # ego along +x at 10 m/s, other along +y (yaw 90) at 5 m/s, both reach (50, 0) region together
    ego = car(0, 0, 0, 10, 0, ex=2, ey=1)
    oth = car(50, -25, 90, 0, 5, ex=2, ey=1)
    thr, t = onc_gt.threat_at(ego, oth, horizon_s=10.0)
    assert thr
    # ego front reaches x=49 (other's left side) at t=4.7; other is already in y-range from t=4.4 -> 4.7
    assert t == pytest.approx(4.7, abs=0.01)
    # other arrives too late: misses within 10 s horizon for ego far past
    late = car(50, -40, 90, 0, 5, ex=2, ey=1)
    assert onc_gt.threat_at(ego, late, horizon_s=10.0) == (False, None)
    assert onc_gt.ttc_geom(ego, late) == math.inf
