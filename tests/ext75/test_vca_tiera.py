"""amendment 75 vca_tiera port. Synthetic only (no models)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
import vca_tiera as v  # noqa: E402


def test_distance_formula_and_filters():
    d = v.vca_distance("car", 500.0, 600.0)                 # h = 100 px
    assert abs(d - 150 * 0.39 * 100 / 100 / 12 * 0.3048) < 1e-9
    assert v.vca_distance("car", 600.0, 700.0) is None       # ymax > 650
    assert v.vca_distance("traffic light", 0, 10) is None


def test_collision_state_median_of_5():
    st = v.CollisionState()
    lv = [st.update(d) for d in (1.0, 1.0, 1.0, 1.0)]
    assert lv == [0, 0, 0, 0]                                  # list not full yet
    assert st.update(1.0) == 2                                 # median 1.0 <= 1.5
    for d in (2.5, 2.5, 2.5):
        st.update(d)
    assert st.level == 1                                       # median 2.5 in (1.5, 3]
    assert st.update(None) == 0 and st.rec == []


def test_ufld_decode_one_lane():
    out = np.full((201, 18, 4), -10.0, np.float32)
    out[200] = 10.0                                            # 'no lane' everywhere
    for i in range(18):
        out[200, i, 1] = -10.0
        out[100, i, 1] = 10.0                                  # lane 1 at cell 100 on every row
    lanes = v.ufld_lanes(out, 1280, 720)
    assert len(lanes) == 4 and len(lanes[1]) == 18 and not lanes[0] and not lanes[2]
    x = 101 * (799 / 199) * 1640 / 800 - 1
    assert abs(lanes[1][0][0] - int(x * 1280 / 1640)) <= 1


def test_collision_point_inside_polygon_nearest():
    poly = np.array([[400, 700], [600, 300], [700, 300], [900, 700]], np.int32)
    dets = [{"xc": 650, "ymax": 500, "dist": 5.0}, {"xc": 650, "ymax": 600, "dist": 2.0}, {"xc": 100, "ymax": 600, "dist": 1.0}]
    assert v.collision_point(dets, poly)["dist"] == 2.0
    assert v.collision_point(dets, None) is None
