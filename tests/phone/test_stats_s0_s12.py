"""stats_s0_s12 helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import stats_s0_s12 as st  # noqa: E402


def _seg(h, l1, aud, valid):
    return {"hours": h, "l1_invalid": l1, "aud_invalid": aud, "valid_set": valid, "l1_valid_onsets": len(valid), "aud_valid_onsets": 0}


def test_bootstrap_identical_systems_is_zero():
    s = {f"s{i}": _seg(0.3, 5, 2, [1, 2]) for i in range(6)}
    b = st.bootstrap(s, s, n=200)
    assert b["l1_invalid_per_h_diff_s12_minus_s0"]["ci95"] == [0.0, 0.0]
    assert b["valid_threats_lost"]["point"] == 0


def test_bootstrap_counts_lost_threats_and_reduction():
    s0 = {f"s{i}": _seg(0.5, 6, 2, [1, 2]) for i in range(4)}
    s12 = {f"s{i}": _seg(0.5, 4, 2, [1]) for i in range(4)}
    b = st.bootstrap(s0, s12, n=200)
    assert abs(b["l1_invalid_per_h_diff_s12_minus_s0"]["point"] - (-4.0)) < 1e-9
    assert b["valid_threats_lost"]["point"] == 4


def test_wilson_bounds():
    lo, hi = st.wilson(41, 70)
    assert 0 < lo < 41 / 70 < hi < 1
    assert st.wilson(0, 0) is None
