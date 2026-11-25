"""amendment 72 a72_ladder helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carla"))
import a72_ladder as al  # noqa: E402


def _frames(gap0=30.0, v_ego=20.0, v_lead=10.0, n=40, dt=0.1):
    out = []
    for i in range(n):
        t = i * dt
        out.append({"t_s": round(t, 3), "gt_gap_m": gap0 - (v_ego - v_lead) * t, "gt_speed_mps": v_ego, "lead_speed_mps": v_lead,
                    "scenario": "CCRb", "hazard_inpath": True})
    return out


def test_onsets_r2_before_r1_when_lead_missing_early():
    fr = _frames()                       # closing 10 m/s from 30 m: GT TTC <= 1.5 s at gap <= 15 m -> t = 1.5 s
    lr = pd.DataFrame({"t": [2.0, 2.1], "r": [10.0, 9.0]})   # app lead only from t = 2.0 s, range correct
    r2, r1 = al.onsets(fr, lr, t_vis=0.0, thr=1.5)
    assert abs(r2 - 1.5) < 1e-6
    assert abs(r1 - 2.0) < 1e-6


def test_onsets_r1_rejects_wrong_range():
    fr = _frames()
    lr = pd.DataFrame({"t": [f["t_s"] for f in fr], "r": [f["gt_gap_m"] * 2 for f in fr]})   # 100 % range error
    r2, r1 = al.onsets(fr, lr, t_vis=0.0, thr=1.5)
    assert r2 is not None and r1 is None


def test_lead_time_and_boot():
    assert al.lead(5.0, None) == 0.0 and al.lead(5.0, 3.5) == 1.5
    a, b = np.full(30, 2.0), np.full(30, 0.5)
    lo, hi = al.boot_diff(a, b)
    assert lo == hi == 1.5
