"""amendment 74 compare_score.paired / summary. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import compare_score as cs  # noqa: E402


def _seg(l1, l1o, aud, audo, valid):
    return {"hours": 0.33, "valid_set": valid, "l1_invalid": l1, "l1_invalid_opt": l1o, "l1_valid_onsets": len(valid),
            "aud_invalid": aud, "aud_invalid_opt": audo, "aud_valid_onsets": 1, "imm_total": 0, "imm_caught": 0}


def test_claim_needs_both_countings():
    ours = {f"s{i}": _seg(2, 2, 1, 1, [1, 2]) for i in range(8)}
    naive_pess_only = {f"s{i}": _seg(8, 2, 1, 1, [1, 2]) for i in range(8)}   # extra false only from unlabelled onsets
    naive_both = {f"s{i}": _seg(8, 8, 4, 4, [1, 2]) for i in range(8)}
    r1 = cs.paired(ours, naive_pess_only, n=300)
    assert r1["l1_claim"] == "no measurable difference"
    r2 = cs.paired(ours, naive_both, n=300)
    assert r2["l1_claim"] == "OURS fewer false" and r2["aud_claim"] == "OURS fewer false"
    assert r2["valid_caught_diff"]["point"] == 0


def test_summary_rates():
    s = cs.summary({"a": _seg(3, 1, 2, 2, [1]), "b": _seg(3, 3, 0, 0, [])})
    assert abs(s["l1_false_per_h_pess"]["value"] - 6 / 0.66) < 1e-9
    assert abs(s["l1_false_per_h_opt"]["value"] - 4 / 0.66) < 1e-9
    assert s["valid_threats_caught"] == 1
