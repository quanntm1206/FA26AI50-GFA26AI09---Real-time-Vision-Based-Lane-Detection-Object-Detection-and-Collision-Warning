"""amendment 30: CARLA replay scorer (scripts/phone/carla_replay_score.py) on synthetic GT."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import carla_replay_score as cs  # noqa: E402


def gt(ttcs, scenario="CCRs", inpath=None):
    return {"scenario": scenario, "ttc": dict(enumerate(ttcs)), "inpath": dict(enumerate(inpath or [True] * len(ttcs)))}


def tracks(levels):
    return pd.DataFrame({"video_ms": [100 * i for i in range(len(levels))], "is_lead": 1, "level": levels})


def test_timely_warning_and_frame_counts():
    g = gt([5.0, 4.0, 3.0, 2.6, 2.2, 1.8])
    r = cs.score_run(tracks([0, 0, 0, 1, 1, 1]), g)
    assert r["fcw_episode"] and r["timely"] and not r["missed"]
    assert (r["tp"], r["fp"], r["fn"], r["false_onsets"]) == (3, 0, 0, 0)


def test_late_warning_is_not_timely_and_early_warning_is_false_onset():
    late = cs.score_run(tracks([0, 0, 0, 0, 0, 1]), gt([5.0, 4.0, 3.0, 2.6, 2.2, 1.8]))
    assert not late["timely"] and not late["missed"] and late["fn"] == 2
    early = cs.score_run(tracks([1, 0, 0, 0, 0, 0]), gt([5.0, 4.0, 3.0, 2.6, 2.2, 1.8]))
    assert early["false_onsets"] == 1 and early["missed"]


def test_fa_episode_no_inpath_and_not_closing_count_as_false():
    g = gt([None, None, None, None], scenario="FOLLOW", inpath=[False, False, True, True])
    r = cs.score_run(tracks([1, 0, 1, 0]), g)
    assert not r["fcw_episode"] and r["false_onsets"] == 2 and r["fp"] == 2
