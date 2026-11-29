"""amendment 15: TTC rules R0..R3 (scripts/eval/v15_combine.py)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import v15_combine as vc  # noqa: E402

nan = float("nan")


def test_rule_ttc():
    assert vc.rule_ttc("R0", 3.0, 2.0, 20.0) == 3.0
    assert vc.rule_ttc("R1", 3.0, 2.0, 20.0) == 2.0
    assert vc.rule_ttc("R2", 3.0, 2.0, 20.0) == 2.0 and vc.rule_ttc("R2", 2.5, 4.0, 20.0) == 2.5
    assert vc.rule_ttc("R2", nan, 4.0, 20.0) == 4.0 and math.isnan(vc.rule_ttc("R2", nan, nan, 20.0))
    assert vc.rule_ttc("R3", 2.6, 3.0, 12.0) == 2.6          # near: ekf_h (the A73 560 s case)
    assert vc.rule_ttc("R3", 2.6, 3.0, 20.0) == 3.0          # far: T3
    assert vc.rule_ttc("R3", 2.6, nan, 20.0) == 2.6          # T3 missing: ekf_h


def test_combine_recomputes_level_with_history():
    f = pd.DataFrame({"frame": [0, 5, 20], "track_id": [1, 1, 1], "det_cls": ["car"] * 3, "conf": [0.9] * 3, "x1": [0.0] * 3,
                      "y1": [0.0] * 3, "x2": [9.0] * 3, "y2": [9.0] * 3, "z_m": [20.0, 19.0, 12.0], "ttc_s": [2.0, 2.0, 2.6],
                      "ttc_rate": [nan] * 3, "level": [0, 0, 0], "in_path": [True] * 3, "lateral_m": [0.0] * 3})
    m = f.assign(ttc_s=[2.0, 2.0, 3.0])
    r0 = vc.combine(f, m, "R0")
    assert r0.level.tolist() == [0, 0, 1]                    # history 0 / 0.5 s < 1 s gated; 2.0 s at 2 s history warns
    r1 = vc.combine(f, m, "R1")
    assert r1.level.tolist()[2] == 0                         # T3 3.0 s > 2.7
    r3 = vc.combine(f, m, "R3")
    assert r3.ttc_s.tolist()[2] == 2.6 and r3.level.tolist()[2] == 1
