"""amendments 31 / 32: box jitter metric (scripts/phone/box_jitter.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import box_jitter as bj  # noqa: E402


def track(h, x0=100.0, y0=100.0, n=None):
    n = n or len(h)
    return pd.DataFrame({"video_ms": [100 * i for i in range(n)], "x1": x0, "y1": y0, "x2": x0 + 50, "y2": [y0 + v for v in h]})


def test_linear_growth_has_zero_jitter():
    r = bj.residuals(bj.frames_of(track([40 + 0.5 * i for i in range(20)])))
    assert len(r) == 14 and np.allclose(r, 0, atol=1e-9)


def test_alternating_noise_is_measured():
    h = [40 + (1.0 if i % 2 else -1.0) for i in range(30)]
    j = bj.jitter(bj.residuals(bj.frames_of(track(h))))
    # 7-frame window over +-1 alternation: the centre residual is +-8/7, so MAD x 1.4826 = 1.4826 * 8 / 7 = 1.694
    assert abs(j["mad"] - 1.4826 * 8 / 7) < 1e-6 and j["gt5"] == 0


def test_two_objects_are_linked_separately_and_gaps_break_chains():
    a = track([40.0] * 10)
    b = track([60.0] * 10, x0=600)
    df = pd.concat([a, b])
    assert len(bj.residuals(bj.frames_of(df))) == 2 * 4
    gap = a[a.video_ms != 500]          # frame 5 missing: two chains of 5 and 4 frames, no full 7-frame window
    assert len(bj.residuals(bj.frames_of(gap))) == 0


def test_predicted_rows_are_ignored():
    df = track([40.0] * 9).assign(predicted=0)
    df.loc[4, "predicted"] = 1
    assert len(bj.residuals(bj.frames_of(df))) == 0
