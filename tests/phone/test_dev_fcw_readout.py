"""amendment 56b readout helpers: onsets_of, match_onsets, group_of, readout on synthetic data."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import dev_fcw_readout as R  # noqa: E402


def _tracks(levels, lead_id=7):
    rows = []
    for k, lv in enumerate(levels):
        rows.append({"video_ms": k * 100, "track_id": lead_id, "cls": "car", "range_m": 20.0, "level": lv, "is_lead": 1 if lv is not None and lv >= 0 else 0})
        rows.append({"video_ms": k * 100, "track_id": 99, "cls": "truck", "range_m": 50.0, "level": 2, "is_lead": 0})
    df = pd.DataFrame(rows)
    return df


def test_onsets_are_rising_edges_of_lead_level():
    tr = _tracks([0, 0, 1, 2, 0, 1, 1])
    ons = R.onsets_of(tr)
    assert [o["t_s"] for o in ons] == [0.2, 0.5]          # non-lead row level 2 is ignored
    assert ons[0]["track"] == 7 and ons[0]["cls"] == "car" and ons[0]["range_m"] == 20.0


def test_frame_without_lead_row_counts_as_level_zero():
    tr = _tracks([1, 1, 1])
    tr.loc[tr["video_ms"] == 100, "is_lead"] = 0          # lead lost at frame 1, back at frame 2 -> second onset
    assert [o["t_s"] for o in R.onsets_of(tr)] == [0.0, 0.2]


def test_match_onsets_dt_track_and_one_to_one():
    a = [{"t_s": 10.0, "track": 1}, {"t_s": 10.3, "track": 2}]
    b = [{"t_s": 10.2, "track": 2}]
    assert R.match_onsets(a, b, 0.5) == [(0, None), (1, 0)]          # |0.1| < |0.2|: the closer left item wins, right used once
    assert R.match_onsets(a, b, 0.5, same_track=True) == [(0, None), (1, 0)]
    assert R.match_onsets([{"t_s": 10.0, "track": 1}], b, 0.5, same_track=True) == [(0, None)]
    assert R.match_onsets([{"t_s": 11.0, "track": 2}], b, 0.5) == [(0, None)]      # dt 0.8 > 0.5


def test_group_of():
    assert R.group_of("invalid", "n", "a") == "invalid_a"
    assert R.group_of("invalid", "n", "c") == "invalid_other"
    assert R.group_of("invalid", "n", float("nan")) == "invalid_other"
    assert R.group_of("valid", "y", None) == "valid_threat"
    assert R.group_of("valid", "n", None) == "valid_nothreat"


def test_readout_kept_and_new():
    labels = pd.DataFrame([
        {"onset_id": "s1_1", "segment": "s1", "t_s": 10.0, "label": "invalid", "threat_developed": "n", "error_group": "a"},
        {"onset_id": "s1_2", "segment": "s1", "t_s": 20.0, "label": "valid", "threat_developed": "y", "error_group": None},
        {"onset_id": "s2_1", "segment": "s2", "t_s": 10.0, "label": "invalid", "threat_developed": "n", "error_group": "b"},
    ])
    ons = {"s1": [{"t_s": 20.9, "track": 3}, {"t_s": 30.0, "track": 4}], "s2": [{"t_s": 11.5, "track": 5}]}
    r = R.readout(labels, ons, 1.0)
    assert r["groups"]["invalid_a"] == {"kept": 0, "total": 1}            # no onset within 1 s of 10.0
    assert r["groups"]["valid_threat"] == {"kept": 1, "total": 1}         # 0.9 s
    assert r["groups"]["invalid_b"] == {"kept": 0, "total": 1}            # 1.5 s away: not kept, and it is a new onset
    assert sorted((n["segment"], n["t_s"]) for n in r["new"]) == [("s1", 30.0), ("s2", 11.5)]
