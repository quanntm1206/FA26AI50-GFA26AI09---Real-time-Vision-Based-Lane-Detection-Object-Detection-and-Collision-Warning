"""amendment 17: VRU TTC candidates (scripts/phone/vru_rules_replay.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import vru_rules_replay as vr  # noqa: E402


def track(cls: str, ttc: list, rng: list | None = None) -> pd.DataFrame:
    n = len(ttc)
    return pd.DataFrame({"track_id": [1] * n, "cls": [cls] * n, "video_ms": [1000 + 100 * i for i in range(n)],
                         "range_m": rng or [10.0] * n, "ttc_s": ttc})


def test_car_rows_identical_in_every_variant():
    t = track("car", [5, 5, 2.0, 2.0, 5, 2.0]).assign(video_ms=[0, 1100, 1200, 1300, 1400, 1500])
    base = vr.levels(t, "base")
    for v in ("V1", "V2", "V3"):
        assert (vr.levels(t, v) == base).all()


def test_v1_needs_three_consecutive_rows():
    t = track("pedestrian", [2.0, 2.0, 9.0, 2.0, 2.0, 2.0]).assign(video_ms=[1000, 1100, 1200, 1300, 1400, 1500])
    t.loc[0, "video_ms"] = 0                                   # history >= 1 s from the second row on
    base = vr.levels(t, "base")
    v1 = vr.levels(t, "V1")
    assert base.tolist() == [0, 1, 0, 1, 1, 1]
    assert v1.tolist() == [0, 0, 0, 0, 0, 1]


def test_v3_drops_slow_closing_vru():
    t = track("pedestrian", [2.0] * 6, [2.0] * 6).assign(video_ms=[0, 1100, 1200, 1300, 1400, 1500])   # closing 1.0 m/s
    assert vr.levels(t, "base").max() == 1 and vr.levels(t, "V3").max() == 0


def test_v2_slope_ttc():
    tt = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    r = 20.0 - 5.0 * tt                                        # closing 5 m/s
    assert abs(vr.slope_ttc(tt, r, 5) - 15.0 / 5.0) < 1e-9
    assert np.isnan(vr.slope_ttc(tt, r, 3))                    # only 4 samples in the window
    assert np.isnan(vr.slope_ttc(tt, 20.0 + tt, 5))            # receding
