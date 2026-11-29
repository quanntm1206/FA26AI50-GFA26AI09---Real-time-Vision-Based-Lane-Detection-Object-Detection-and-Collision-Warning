"""amendment 66: ETTC hysteresis input (warn_rules_replay.TtcEkfH ettc_w) and the corridor lateral of pc_ttc_kitti. Synthetic data only."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import pc_ttc_kitti as pc  # noqa: E402
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()


def test_ettc_from_tau_formula():
    assert wr.ettc_from_tau(2.0, -1.0) == 2.0                     # C = 0
    e = wr.ettc_from_tau(2.0, -0.5)                               # C = -0.5 -> clipped to -0.45
    assert math.isfinite(e) and e > 2.0
    assert wr.ettc_from_tau(2.0, -0.5) == pytest.approx(2.0 * (math.sqrt(1 - 0.9) - 1) / -0.45)
    assert wr.ettc_from_tau(2.0, -1.5) == pytest.approx(2.0 * (math.sqrt(2.0) - 1) / 0.5)   # ~1.657
    assert wr.ettc_from_tau(2.0, -1.5) < 2.0
    assert wr.ettc_from_tau(2.0, -100.0) == pytest.approx(2.0 * (math.sqrt(5.0) - 1) / 2.0)   # C clipped to 2.0


def braking_track(n=33, z0=50.0, v=6.0, a=4.0) -> pd.DataFrame:
    """Z(t) = z0 - v t - a t^2 / 2 at 10 fps, box height h = 100 * 40 / Z, lead row."""
    t = np.arange(n) / 10.0
    z = z0 - v * t - a * t * t / 2.0
    return pd.DataFrame({"video_ms": np.arange(n) * 100, "track_id": 1, "cls": "car", "x1": 0.0, "x2": 0.0, "y1": 0.0,
                         "y2": 100.0 * 40.0 / z, "v2m_m": z, "range_m": z, "is_lead": 1, "predicted": 0, "level": 0,
                         "ttc_s": np.nan})


def first_on(lv) -> int:
    lv = np.asarray(lv)
    return int(np.argmax(lv >= 1)) if (lv >= 1).any() else len(lv)


def test_ettc_warns_earlier_on_accelerating_closing():
    tr = braking_track()
    lv0, ttc0 = wr.mirror(tr, P)
    lv1, ttc1 = wr.mirror(tr, P, ettc_w=0.5)
    assert (lv0 >= 1).any()
    assert first_on(lv1) < first_on(lv0)
    np.testing.assert_array_equal(ttc0, ttc1)                     # returned ttc stays the plain EKF value


def test_without_option_equals_default():
    tr = braking_track()
    lv0, ttc0 = wr.mirror(tr, P)
    lv1, ttc1 = wr.mirror(tr, P, ettc_w=None)
    np.testing.assert_array_equal(lv0, lv1)
    np.testing.assert_array_equal(ttc0, ttc1)


def test_u1_and_ettc_are_exclusive():
    with pytest.raises(ValueError):
        wr.TtcEkfH(P, u1_z=1.0, ettc_w=0.5)


def test_lateral_m():
    assert pc.lateral_m(700.0, 400.0, 600.0, 1.5, 360.0) == pytest.approx(100.0 * 1.5 / 40.0)
    assert pc.lateral_m(700.0, 361.0, 600.0, 1.5, 360.0) is None     # y2 <= horizon + 1
    assert pc.lateral_m(700.0, 361.5, 600.0, 1.5, 360.0) is not None
    assert pc.lateral_m(700.0, 400.0, 600.0, 1.5, 300.0) == pytest.approx(100.0 * 1.5 / 100.0)   # horizon moves the lateral
