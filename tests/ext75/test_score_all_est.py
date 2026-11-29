"""amendment 75b estimate helpers of score_all (synthetic)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
sa = pytest.importorskip("score_all")


def _seg(pess, opt):
    return {"hours": 0.5, "l1_invalid": pess, "l1_invalid_opt": opt, "aud_invalid": pess, "aud_invalid_opt": opt}


def test_estimated_interpolates_between_bounds():
    est = sa.estimated({"s": _seg(10, 4)}, 0.5)
    assert est["s"]["l1_invalid_est"] == 7.0


def test_new_labels_shares(tmp_path):
    exp = tmp_path / "labels.csv"
    pd.DataFrame({"onset_id": ["x75_0001", "x75_0002", "x75_0003"], "clip": "", "label": ["invalid", "valid", ""], "threat_developed": ["n", "y", ""],
                  "note": ""}).to_csv(exp, index=False)
    mp = tmp_path / "map.csv"
    pd.DataFrame({"onset_id": ["x75_0001", "x75_0002", "x75_0003"], "segment": ["s1", "s1", "s2"], "t_s": [1.0, 5.0, 9.0],
                  "systems": ["A;B", "A", "B"]}).to_csv(mp, index=False)
    csv, sh = sa.new_labels(exp, mp, tmp_path / "out.csv")
    assert sh["A"]["n"] == 2 and sh["A"]["invalid"] == 1 and sh["B"]["n"] == 1      # unlabelled x75_0003 not counted
    assert len(pd.read_csv(csv)) == 2


def test_paired_est_claim_when_clearly_fewer():
    a = {f"s{i}": _seg(2, 2) for i in range(8)}
    b = {f"s{i}": _seg(12, 2) for i in range(8)}
    r = sa.paired_est(a, b, ["valid"] * 20, ["invalid"] * 20, n=300)
    assert r["l1_claim"] == "OURS fewer false"


def test_label_page_ui_fixes_apply_once():
    import label_blind as lb
    html = lb.TEMPLATE.read_text(encoding="utf-8") if lb.TEMPLATE.is_file() else None
    if html is None:
        pytest.skip("label_t11 template not on this machine")
    once = lb.fix_ui(html)
    assert lb.fix_ui(once) == once and "v.dataset.clip !== d.clip" in once and "k === \"r\") jump()" in once
