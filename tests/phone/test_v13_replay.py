"""amendment 14 step 3: warning rule of scripts/phone/v13_replay.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import v13_replay as vr  # noqa: E402


def test_level_gate_on40_and_closing():
    assert vr.level_of(20.0, 2.0, 2.0) == 1            # 10 m/s closing, TTC 2.0 s
    assert vr.level_of(10.0, 1.2, 2.0) == 2
    assert vr.level_of(45.0, 2.0, 2.0) == 0            # beyond 40 m
    assert vr.level_of(60.0, 2.0, 2.0) == 0
    assert vr.level_of(39.0, 1.5, 2.0) == 0            # 26 m/s closing > 25 (oncoming)
    assert vr.level_of(20.0, 2.0, 0.5) == 0            # history < 1 s
    assert vr.level_of(1.0, 2.5, 2.0) == 0             # closing 0.4 m/s <= 0.5
    assert vr.level_of(math.nan, 2.0, 2.0) == 0 and vr.level_of(20.0, -1.0, 2.0) == 0


def test_lead_series_uses_the_estimate_of_that_time():
    import pandas as pd
    lead = pd.DataFrame({"video_ms": [1000, 2000, 3000], "track_id": [7, 7, 7]})
    est = {7: ([0.9, 1.9, 2.9], [20.0, 19.0, 18.0], [5.0, 2.0, 1.2])}   # history, not only the last value
    ts, lv, rg = vr.lead_series(lead, est, {7: 0.0})
    assert rg == [20.0, 19.0, 18.0] and lv == [0, 1, 2]
    _, _, rg2 = vr.lead_series(lead.assign(video_ms=[1000, 2000, 3600]), est, {7: 0.0})
    assert math.isnan(rg2[2])                          # newest estimate 0.7 s old > 0.5 s


def test_onsets_are_rising_edges_in_window():
    ts = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    lv = [1, 1, 0, 2, 2, 1]
    assert vr.onsets(ts, lv, 0.0, 10.0) == [1.0, 4.0]
    assert vr.onsets(ts, lv, 2.0, 10.0) == [4.0]
