"""amendment 32 M3: 1-Euro box smoothing replay (scripts/phone/smooth_replay.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import box_jitter as bj  # noqa: E402
import smooth_replay as sr  # noqa: E402


def test_smoothing_lowers_jitter_of_a_noisy_still_box_and_keeps_rows():
    rng = np.random.default_rng(0)
    n = 60
    h = 50 + rng.normal(0, 2.0, n)
    df = pd.DataFrame({"video_ms": [100 * i for i in range(n)], "track_id": 7, "x1": 100.0, "y1": 100.0, "x2": 160.0,
                       "y2": 100.0 + h, "predicted": 0})
    out = sr.smooth(df)
    assert len(out) == n and (out.track_id == 7).all()
    raw = bj.jitter(bj.residuals(bj.frames_of(df)))["mad"]
    sm = bj.jitter(bj.residuals(bj.frames_of(out)))["mad"]
    assert sm < 0.6 * raw


def test_first_box_is_unchanged_and_tracks_are_independent():
    df = pd.DataFrame({"video_ms": [0, 0, 100, 100], "track_id": [1, 2, 1, 2], "x1": [0.0, 500.0, 0.0, 500.0],
                       "y1": [0.0, 0.0, 0.0, 0.0], "x2": [50.0, 560.0, 50.0, 560.0], "y2": [40.0, 80.0, 44.0, 80.0], "predicted": 0})
    out = sr.smooth(df)
    assert np.allclose(out.loc[0, ["x1", "y1", "x2", "y2"]].to_numpy(float), [0, 0, 50, 40])
    assert np.allclose(out.loc[3, ["x1", "y1", "x2", "y2"]].to_numpy(float), [500, 0, 560, 80])
    assert 40 < out.loc[2, "y2"] < 44
