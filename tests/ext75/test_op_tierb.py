"""amendment 75 op_tierb: openpilot / flowpilot lead into our rule. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
import op_tierb as ot  # noqa: E402


def _df(xs, v_lead, prob=0.9, dt=0.05):
    return pd.DataFrame({"t_s": np.arange(len(xs)) * dt, "src_t_s": np.arange(len(xs)) * dt, "lead_x": xs, "lead_y": 0.0, "lead_v": v_lead,
                         "lead_a": 0.0, "lead_prob": prob})


def test_closing_lead_reaches_audible():
    params = ot.wr.load_params()
    xs = np.linspace(30.0, 5.0, 101)               # closing 5 m/s over 5 s at 20 Hz
    tr = ot.levels(_df(xs, 5.0), np.full(len(xs), 10.0), params)
    assert tr.level.max() == 2
    first_aud = tr[tr.level == 2].iloc[0]
    assert float(first_aud.range_m) <= 1.5 * 5.0 + 0.5   # audible at TTC <= 1.5 s (range <= 7.5 m at 5 m/s)


def test_low_prob_and_far_or_receding_are_silent():
    params = ot.wr.load_params()
    xs = np.linspace(30.0, 5.0, 101)
    assert len(ot.levels(_df(xs, 5.0, prob=0.3), np.full(len(xs), 10.0), params)) == 0       # prob <= 0.5 -> no lead row
    far = ot.levels(_df(np.full(50, 60.0), 0.0), np.full(50, 20.0), params)                    # 60 m > 40 m gate
    assert far.level.max() == 0
    rec = ot.levels(_df(np.linspace(10, 20, 50), 15.0), np.full(50, 10.0), params)              # lead faster: opening
    assert rec.level.max() == 0


def test_ego_at_nearest_within_tolerance():
    v = ot.ego_at(np.array([0.0, 1.0, 5.0]), np.array([0.0, 0.9, 2.0]), np.array([1.0, 2.0, 3.0]))
    assert v[0] == 1.0 and v[1] == 2.0 and np.isnan(v[2])
