"""amendment 69: S17u / S17s (road2 OSM context) and S18 (driver already decelerating) onset suppressors. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()
CAL = {"cx": 640.0, "v0": 360.0, "H": 1.4}


def track(n=None, z0=40.0, closing=10.0, ego=8.0, along=0.0):
    """Lead closing at a constant speed, straight ahead (box centred, height ~ 1/z so the EKF sees looming), ego speed / along constant;
    stops before z reaches 4 m."""
    n = n or int((z0 - 4.0) / closing * 10)
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    y2 = 360.0 + 640.0 * 1.4 / z
    return pd.DataFrame({"video_ms": k * 100, "track_id": 1, "cls": "car", "x1": 600.0, "x2": 680.0, "y1": y2 - 1500.0 / z, "y2": y2,
                         "v2m_m": z, "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan,
                         "ego_speed_mps": ego, "ego_along_mps2": along})


def road2(n=60, two_way=1, lanes=4, sig=-1.0):
    return pd.DataFrame({"video_ms": np.arange(n) * 100, "way_id": 7, "lanes": lanes, "two_way": two_way, "maxspeed_kmh": -1,
                         "dist_signal_ahead_m": sig, "junction_ahead_m": -1.0})


def first_on(lv):
    lv = np.asarray(lv)
    return int(np.argmax(lv >= 1)) if (lv >= 1).any() else -1


def run(tr, spec, r2=None):
    return wr.mirror(tr, P, suppress=wr.parse_suppress(spec), calib=CAL, road2=r2)[0]


def test_parse_and_suffix():
    sup = wr.parse_suppress("S17u:m=2,lanes=3;S17s:d=30,v=15;S18:w=1,a=0.5")
    assert sup["S17u"] == {"m": 2.0, "lanes": 3.0} and sup["S18"] == {"w": 1.0, "a": 0.5}
    assert wr.suppress_suffix({"S18": sup["S18"]}).startswith("_S18")


def test_s17u_blocks_oncoming_on_multilane_two_way_only():
    tr = track(closing=20.0, ego=8.0)                 # closing 20 > ego 8 + m 2 -> oncoming signature, X constant
    lv0 = wr.mirror(tr, P)[0]
    assert first_on(lv0) >= 0
    assert first_on(run(tr, "S17u:m=2,lanes=3", road2(lanes=4))) == -1
    np.testing.assert_array_equal(run(tr, "S17u:m=2,lanes=3", road2(lanes=2)), lv0)       # too few lanes
    np.testing.assert_array_equal(run(tr, "S17u:m=2,lanes=3", road2(two_way=0)), lv0)     # one-way
    slow = track(closing=6.0, ego=8.0)                # closing below ego speed: same-direction lead, kept
    np.testing.assert_array_equal(run(slow, "S17u:m=2,lanes=3", road2()), wr.mirror(slow, P)[0])


def test_s17s_signal_ahead_and_slow():
    tr = track(ego=3.0)                               # 10.8 km/h
    lv0 = wr.mirror(tr, P)[0]
    assert first_on(run(tr, "S17s:d=30,v=15", road2(sig=20.0))) == -1
    np.testing.assert_array_equal(run(tr, "S17s:d=30,v=15", road2(sig=50.0)), lv0)        # signal too far
    np.testing.assert_array_equal(run(track(ego=6.0), "S17s:d=30,v=15", road2(sig=20.0)), wr.mirror(track(ego=6.0), P)[0])   # 21.6 km/h


def test_s18_driver_already_decelerating():
    tr = track(along=-1.2)
    lv0 = wr.mirror(tr, P)[0]
    assert first_on(lv0) >= 0
    assert first_on(run(tr, "S18:w=1,a=1.0")) == -1
    np.testing.assert_array_equal(run(tr, "S18:w=1,a=1.5"), lv0)                          # not hard enough
    np.testing.assert_array_equal(run(track(along=0.3), "S18:w=1,a=0.5"), wr.mirror(track(along=0.3), P)[0])


def test_s18_helper():
    h = [(0.0, -1.0), (0.5, -1.2), (1.0, -0.8)]
    assert wr._s18_reacting(h, 1.0, 1.0, 0.9)
    assert not wr._s18_reacting(h, 1.0, 1.0, 1.1)
    assert not wr._s18_reacting(h[:2], 1.0, 1.0, 0.5)                                       # < 3 samples


def test_s17_needs_road2():
    with pytest.raises(ValueError):
        run(track(), "S17s:d=30,v=15", None)
