"""amendment 69c headway tier helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import headway_tier as ht  # noqa: E402


def series(r, v, dt=0.1):
    n = len(r)
    return pd.DataFrame({"t_s": np.arange(n) * dt, "range_m": r, "v_ego": v})


def test_tier_needs_hold_and_speed():
    s = series([7.0] * 30, [14.0] * 30)            # headway 0.5 s at 50 km/h
    on, ons = ht.tier_on(s, 0.6)
    assert ons == [1.0] and not on[:10].any() and on[10:].all()
    _, ons = ht.tier_on(series([7.0] * 30, [7.0] * 30), 1.2)    # 25 km/h: below 30 km/h, never
    assert ons == []
    _, ons = ht.tier_on(series([7.0] * 8 + [50.0] + [7.0] * 8, [14.0] * 17), 0.6)   # never held 1 s
    assert ons == []


def test_lead_series_nearest_ego():
    tr = pd.DataFrame({"video_ms": [0, 100, 100], "is_lead": [1, 1, 1], "v2m_m": [10.0, 12.0, 9.0]})
    ego = pd.DataFrame({"video_ms": [0, 100], "speed_mps": [10.0, 11.0]})
    s = ht.lead_series(tr, ego)
    assert list(s.range_m) == [10.0, 9.0] and list(s.v_ego) == [10.0, 11.0]


def test_loso_picks_smallest_h_meeting_carla():
    a73 = {"a": {"hours": 1.0, "h0.6": 2, "h0.8": 5, "h1.0": 9}, "b": {"hours": 1.0, "h0.6": 3, "h0.8": 6, "h1.0": 10}}
    carla = {"h0.6": {"share": 0.5}, "h0.8": {"share": 0.85}, "h1.0": {"share": 0.95}}
    r = ht.loso(a73, carla)
    assert r["chosen"] == {"a": 0.8, "b": 0.8} and r["held_out_rate_per_h"] == 5.5 and r["gate"]["pass"]
