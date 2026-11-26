"""sbs_render helpers (synthetic, no video)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
sr = pytest.importorskip("sbs_render")


def test_windows_pick_busiest_then_calm():
    on = {"A": {"s": {"onsets": [(100.0, 2.0), (300.0, 2.0)], "dur_s": 600.0}},
          "B": {"s": {"onsets": [(101.0, 2.0)], "dur_s": 600.0}}}
    w = sr.windows(on, "s", k=1, win=16.0)
    assert w[0][1] == 2 and w[0][0] <= 100.0 <= w[0][0] + 16      # both systems
    assert w[-1] == (60.0, 0)                                      # calm window, no onset nearby


def test_at_nearest_within_70ms():
    tr = pd.DataFrame({"_t": [1.0, 1.1], "level": ["0", "1"]})
    assert sr.at(tr, 1.09)["level"].tolist() == ["1"]
    assert sr.at(tr, 1.5).empty


def test_panel_draws_border_on_warning():
    fr = np.zeros((1080, 1920, 3), np.uint8)
    rows = pd.DataFrame({"level": ["2"], "ttc_s": ["1.2"], "range_m": ["8"], "x1": ["100"], "y1": ["100"], "x2": ["300"], "y2": ["300"]})
    p = sr.panel(fr, "X", rows, 960, 540)
    assert tuple(p[539, 480]) == (0, 0, 255)                       # red border at the bottom edge
