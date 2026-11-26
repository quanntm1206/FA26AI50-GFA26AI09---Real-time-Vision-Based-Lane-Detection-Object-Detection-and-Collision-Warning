"""amendment 75 fill_gaps + loso_eval.run_onsets: onsets after lead-less gaps are found. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import fill_gaps as fg  # noqa: E402
import loso_eval as le  # noqa: E402


def _tr(times_ms, levels):
    return pd.DataFrame({"t_ns": [str(t * 1000000) for t in times_ms], "video_ms": [str(t) for t in times_ms], "is_lead": "1",
                         "level": [str(v) for v in levels], "ttc_s": ""})


def test_warning_only_rows_get_onsets_after_fill():
    tr = _tr([5000, 5100, 5200, 9000, 9100], [2, 2, 2, 2, 2])          # open-adas style: rows only while warning
    assert le.run_onsets(tr) == []                                       # the bug: no level-0 row before
    on = le.run_onsets(fg.fill(tr))
    assert [round(t, 1) for t, _ in on] == [5.0, 9.0]


def test_existing_rows_kept_and_step_50ms():
    tr = _tr([0, 50, 100, 400], [0, 0, 1, 1])
    out = fg.fill(tr)
    assert len(out) == 9                                                 # 0..400 every 50 ms
    assert out[out.video_ms.astype(int) == 100].level.iloc[0] in ("1", 1)
