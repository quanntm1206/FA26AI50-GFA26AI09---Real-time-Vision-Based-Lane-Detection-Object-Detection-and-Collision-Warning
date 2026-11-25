"""amendment 69d brake_light_label_page.onset_rows. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import brake_light_label_page as lp  # noqa: E402


def test_onset_rows_picks_rising_edges_only():
    df = pd.DataFrame({"video_ms": [0, 100, 200, 300, 400, 500], "level": [0, 1, 1, 0, 2, 2]})
    assert list(lp.onset_rows(df)["video_ms"]) == [100, 400]


def test_onset_rows_one_row_per_frame_highest_level():
    df = pd.DataFrame({"video_ms": [0, 100, 100], "level": [0, 0, 1]})
    assert list(lp.onset_rows(df)["video_ms"]) == [100]
