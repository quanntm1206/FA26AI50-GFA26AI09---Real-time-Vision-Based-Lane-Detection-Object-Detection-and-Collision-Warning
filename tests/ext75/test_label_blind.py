"""amendment 75 label_blind: clustering and the rebuilt page declaration. Synthetic (no video)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
lb = pytest.importorskip("label_blind")


def test_cluster_merges_within_1s_same_segment():
    items = [{"system": "A", "segment": "s1", "t_s": 10.0, "box": None}, {"system": "B", "segment": "s1", "t_s": 10.8, "box": [1, 2, 3, 4]},
             {"system": "B", "segment": "s1", "t_s": 12.5, "box": None}, {"system": "A", "segment": "s2", "t_s": 10.2, "box": None}]
    cl = lb.cluster(items)
    assert len(cl) == 3
    assert cl[0]["systems"] == {"A", "B"} and cl[0]["box"] == [1, 2, 3, 4]


def test_page_declaration_has_new_key_and_no_system_names(tmp_path, monkeypatch):
    tpl = tmp_path / "t.html"
    tpl.write_text('<script>\nconst DATA = [{"id": "old"}], COLS = ["a"], RAW = [{"a": 1}], KEY = "fcw-labels-" + "label_t11";\nshow(0);\n</script>',
                   encoding="utf-8")
    monkeypatch.setattr(lb, "TEMPLATE", tpl)
    html = lb.page([{"id": "x75_0001", "clip": "clips/x75_0001.mp4"}], [{"onset_id": "x75_0001", "clip": "clips/x75_0001.mp4"}])
    assert '"label_a75"' in html and "label_t11" not in html and '"old"' not in html
    assert html.count("const DATA = ") == 1 and "show(0);" in html
