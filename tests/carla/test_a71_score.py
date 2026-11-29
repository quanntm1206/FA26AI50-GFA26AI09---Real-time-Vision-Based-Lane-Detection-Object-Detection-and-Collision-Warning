"""amendment 71 a71_score. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carla"))
import a71_score as sc  # noqa: E402


def _rows(scen, ttcs):
    return [{"episode": f"c__ep{i}_{scen}_ClearNoon_72kmh", "scenario": scen, "collision": True, "gt_ttc_at_aud": t, "gt_ttc_at_l1": 3.0,
             "lead_aud": 1.0, "lead_l1": 2.0} for i, t in enumerate(ttcs)]


def test_scenario_pass_needs_5_of_7_at_the_line():
    df = pd.DataFrame(_rows("CCRs", [2.1, 2.2, 2.5, 2.1, 2.3, 1.0, None]) + _rows("CCRm", [2.0] * 5 + [1.9, 1.9])
                      + _rows("CCRb", [2.4] * 4 + [2.39, None, None]))
    r = sc.score(df)
    assert r["LVS"]["audible_pass"] == 5 and r["LVS"]["pass"]
    assert r["LVM"]["pass"]
    assert r["LVD"]["audible_pass"] == 4 and not r["LVD"]["pass"] and r["LVD"]["audible_no_onset"] == 2
    assert r["OVERALL"] == "FAIL"
