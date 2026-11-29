"""amendment 14: v13 pipeline rows -> phone tracks.csv (scripts/eval/v13_rows_to_tracks.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import v13_rows_to_tracks as cv  # noqa: E402


def rows() -> pd.DataFrame:
    return pd.DataFrame({
        "frame": [0, 0, 0, 1, 1], "track_id": [1, 2, 3, 1, 2], "det_cls": ["car", "car", "truck", "car", "car"],
        "conf": [0.9] * 5, "x1": [0.0] * 5, "y1": [0.0] * 5, "x2": [10.0] * 5, "y2": [10.0] * 5,
        "z_m": [20.0, 12.0, 8.0, 19.0, np.nan], "ttc_s": [np.nan, 3.0, 2.0, 2.5, np.nan], "ttc_rate": [np.nan] * 5,
        "level": [0, 0, 1, 1, 0], "in_path": [True, True, False, True, True], "lateral_m": [0.1] * 5})


def test_lead_is_nearest_in_path_object_per_frame():
    t = cv.to_tracks(rows())
    assert t.is_lead.tolist() == [0, 1, 0, 1, 0]      # frame 0: track 2 (12 m, track 3 is closer but not in path); frame 1: track 1
    assert t.video_ms.tolist() == [0, 0, 0, 100, 100]
    assert list(t.columns) == cv.COLS
    assert t.range_m.isna().tolist() == [False, False, False, False, True]


def test_no_in_path_object_no_lead(tmp_path):
    r = rows().assign(in_path=False)
    assert cv.to_tracks(r).is_lead.sum() == 0
    d = tmp_path / "x_v13_methods" / "math_math"
    d.mkdir(parents=True)
    rows().to_csv(d / "rows_0001.csv", index=False)
    assert cv.main(["--methods", str(tmp_path / "x_v13_methods"), "--out", str(tmp_path / "o")]) == 0
    run = tmp_path / "o" / "math_math_0001"
    assert json.loads((run / "headless.json").read_text())["video"] == "kitti_0001.mp4"
    rc = json.loads((run / "run.json").read_text())["settings"]["run_config"]
    assert rc == {"range": "pc_math", "ttc": "pc_math", "lead": "pc"}
    assert len(pd.read_csv(run / "tracks.csv")) == 5
