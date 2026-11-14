"""Tests of scripts/report/build_final_report.py: number formatting, missing-source wording, key lookup, collect() on tmp files
and section assembly on a tiny dict. Pure python, files only under tmp_path."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "report"))
import build_final_report as bf  # noqa: E402

HEADINGS = ["## 1. Tổng quan hệ thống", "## 2. Object", "## 3. Lane", "## 4. Depth/range + TTC/FCW",
            "## 5. FPS của app trên A73", "## 6. Điện thoại so với teacher và so với model PC", "## 7. Bảng gate", "## 8. Việc còn mở"]


# ---- number formatting
def test_fmt_num_decimals_and_ints():
    assert bf.fmt_num(0.55126, 4) == "0.5513"
    assert bf.fmt_num(14.4444, 2) == "14.44"
    assert bf.fmt_num(7) == "7"
    assert bf.fmt_num(-0.0444, 4, signed=True) == "-0.0444"
    assert bf.fmt_num(0.0206, 4, signed=True) == "+0.0206"
    assert bf.fmt_num(0.629, 1, pct=True) == "62.9%"


def test_fmt_num_missing_and_text():
    assert bf.fmt_num(None) == "chưa có số"
    assert bf.fmt_num(float("nan")) == "chưa có số"
    assert bf.fmt_num(math.inf) == "chưa có số"
    assert bf.fmt_num(bf.Missing("file not found: x.json")) == "chưa có số (file not found: x.json)"
    assert bf.fmt_num("range=v2m") == "range=v2m"


def test_fmt_ci_and_verdict():
    assert bf.fmt_ci([0.1, 0.25]) == "[0.1000, 0.2500]"
    assert bf.fmt_ci(None) == "chưa có số"
    assert bf.fmt_ci([0.1, None]) == "chưa có số"
    assert bf.fmt_ci(bf.Missing("why")) == "chưa có số (why)"
    assert bf.fmt_verdict(True) == "PASS"
    assert bf.fmt_verdict(False) == "FAIL"
    assert bf.fmt_verdict(None) == "chưa có số"
    assert bf.fmt_verdict("not evaluable") == "không đánh giá được"
    assert bf.fmt_verdict(bf.Missing("r")) == "chưa có số (r)"


def test_missing_text():
    assert bf.missing_text() == "chưa có số"
    assert bf.missing_text("lý do") == "chưa có số (lý do)"


# ---- lookup and statistics
def test_get_path_dict_list_selector():
    obj = {"a": {"b": [10, 20]}, "rows": [{"id": "x", "v": 1}, {"id": "y", "v": 2}], "s": {"k.tflite": 5}}
    assert bf.get_path(obj, ["a", "b", 1]) == 20
    assert bf.get_path(obj, ["rows", {"id": "y"}, "v"]) == 2
    assert bf.get_path(obj, ["s", "k.tflite"]) == 5


def test_read_value_missing_reasons():
    obj = {"a": {"b": None}, "rows": [{"id": "x"}]}
    assert bf.read_value(obj, ["a", "b"]).reason.startswith("null value: a/b")
    assert bf.read_value(obj, ["a", "zz"]).reason.startswith("key not found: a/zz")
    assert bf.read_value(obj, ["rows", {"id": "q"}, "v"]).reason.startswith("key not found: rows/[id=q]/v")
    assert bf.read_value(obj, ["rows", 5]).reason.startswith("key not found")


def test_mean_std_hand_computed():
    m, s = bf.mean_std([1.0, 2.0, 3.0])
    assert m == 2.0 and abs(s - 1.0) < 1e-12
    m, s = bf.mean_std([0.5])
    assert m == 0.5 and isinstance(s, bf.Missing)
    m, s = bf.mean_std([0.5, None])
    assert isinstance(m, bf.Missing) and isinstance(s, bf.Missing)


def test_parse_gate_and_ge():
    assert bf.parse_gate("VAL full F1 >= 0.755368") == 0.755368
    assert isinstance(bf.parse_gate("no number here"), bf.Missing)
    assert isinstance(bf.parse_gate(None), bf.Missing)
    assert bf.ge(0.76, 0.755) is True
    assert bf.ge(0.74, 0.755) is False
    assert isinstance(bf.ge(None, 0.755), bf.Missing)


def test_table():
    t = bf.table(["a", "b"], [[1, "x"], [2, "y"]])
    assert t == ["| a | b |", "|---|---|", "| 1 | x |", "| 2 | y |"]


# ---- collect on tmp files
def test_collect_reads_keys_and_reports_missing(tmp_path):
    (tmp_path / "one.json").write_text(json.dumps({"m": {"x": 0.5, "n": None}, "rows": [{"id": "r", "v": 3}]}), encoding="utf-8")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    files = {"one": "one.json", "gone": "gone.json", "bad": "bad.json", "idle": "idle.json"}
    spec = [("x", "one", ["m", "x"]), ("n", "one", ["m", "n"]), ("zz", "one", ["m", "zz"]), ("v", "one", ["rows", {"id": "r"}, "v"]),
            ("g", "gone", ["a"]), ("b", "bad", ["a"]), ("u", "nofile", ["a"])]
    values, sources = bf.collect(files, spec, tmp_path)
    assert values["x"] == 0.5 and values["v"] == 3
    assert values["n"].reason.startswith("null value")
    assert values["zz"].reason.startswith("key not found")
    assert values["g"].reason == "file not found: gone.json"
    assert values["b"].reason.startswith("cannot read bad.json")
    assert values["u"].reason == "unknown file id: nofile"
    by_id = {f["id"]: f for f in sources["files"]}
    assert by_id["one"]["status"] == "read" and by_id["one"]["keys"] == ["m/x", "m/n", "m/zz", "rows/[id=r]/v"]
    assert by_id["gone"]["status"] == "missing"
    assert by_id["bad"]["status"] == "unreadable"
    assert by_id["idle"]["status"] == "not requested"
    assert sources["unresolved"] == ["b", "g", "n", "u", "zz"]


def test_collect_does_not_duplicate_keys(tmp_path):
    (tmp_path / "one.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    values, sources = bf.collect({"one": "one.json"}, [("p", "one", ["a"]), ("q", "one", ["a"])], tmp_path)
    assert sources["files"][0]["keys"] == ["a"] and values["p"] == values["q"] == 1


def test_spec_ids_are_unique_and_files_known():
    spec = bf.build_spec()
    ids = [s[0] for s in spec]
    assert len(ids) == len(set(ids))
    assert {s[1] for s in spec} <= set(bf.FILES)


# ---- assembly on a tiny dict
def test_build_report_empty_dict_has_all_sections_and_missing_wording():
    md = bf.build_report({})
    positions = [md.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert "chưa có số" in md
    assert "Traceback" not in md


def test_build_report_tiny_dict_numbers_and_verdicts():
    vals = {"d1_map50": 0.630294, "d1_map50_95": 0.379746, "d1_pass": True,
            "o2_value": 0.5513, "o2_threshold": 0.5673, "o2_g1": False, "o2_best_pt": 0.5511,
            "db_map50": 0.5748, "db_g1_pass": True,
            "w640_gate": "VAL full F1 >= 0.755368",
            "w640_s17_val_f1": 0.759671, "w640_s29_val_f1": 0.758502, "w640_s43_val_f1": 0.748902,
            "w640_s17_pass": True, "w640_s29_pass": True, "w640_s43_pass": False,
            "app_F13_fps": 14.44, "app_F13_warn": 12.17, "app_F13_t10": True, "app_F13_t15": False,
            "app_F11U_report_only": True, "app_F11U_fps": 17.5,
            "concl_winner": "F13", "concl_t10_pass": ["F11", "F12"], "concl_t15_failed": True}
    md = bf.build_report(vals)
    assert "mAP50 0.6303, mAP50-95 0.3797" in md
    assert "O2 448x800 distill (last.pt, val 448x800) | 0.5513 | FAIL" in md
    assert "D-b 544x960 (TFLite fp16) | 0.5748 | PASS" in md
    assert "2/3 seed đạt gate. Trung bình 0.7557 ± 0.0059, hơn gate 0.0003" in md
    assert "| F13 | 14.44 | 12.17 | PASS | FAIL |" in md
    assert "| F11U | 17.50 | chưa có số" in md and "chỉ báo cáo (1 run)" in md
    assert "đạt ở F11, F12" in md
    assert "không biến thể nào đạt" in md
    assert "Mặc định app = F13" in md
    # a value that was not supplied is never replaced by a guess
    assert "| F0 | chưa có số (" in md


def test_derive_over_seeds():
    d = bf.derive({"w640_gate": "VAL full F1 >= 0.75", "w640_s17_val_f1": 0.76, "w640_s29_val_f1": 0.76, "w640_s43_val_f1": 0.74,
                   "w640_s17_pass": True, "w640_s29_pass": True, "w640_s43_pass": False})
    assert d["w640_gate_value"] == 0.75
    assert abs(d["w640_mean"] - 0.7533333333) < 1e-9
    assert d["w640_npass"] == 2
    assert abs(d["w640_margin"] - 0.0033333333) < 1e-9
    empty = bf.derive({})
    assert isinstance(empty["w640_mean"], bf.Missing) and isinstance(empty["w640_npass"], bf.Missing) and isinstance(empty["w640_margin"], bf.Missing)


def test_chart_lines_link_or_note():
    items = [("app/a.png", "A"), ("app/b.png", "B")]
    assert bf.chart_lines(items, {"app/a.png"}) == ["![A](../app/a.png)", "Hình `docs/reports/app/b.png`: chưa có trong nhánh này."]
    assert bf.chart_lines(items, None) == ["![A](../app/a.png)", "![B](../app/b.png)"]


def test_gate_table_rows_have_five_cells_and_all_parts():
    rows = bf.gate_rows(bf.derive({}))
    assert all(len(r) == 5 for r in rows)
    assert {r[0] for r in rows} == {"Object", "Lane", "Range", "TTC", "App"}


def test_main_writes_md_and_sources_without_docx(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "o2.json").write_text(json.dumps({"value": 0.5513, "threshold": 0.5673, "G1": False, "best_pt_mAP50": 0.5511, "pass": False}), encoding="utf-8")
    out = tmp_path / "out"
    code = bf.main(["--repo", str(tmp_path), "--out-dir", str(out), "--file", f"o2={src / 'o2.json'}", "--no-docx"])
    assert code == 0
    md = (out / "bao_cao_cuoi_FA26AI71.md").read_text(encoding="utf-8")
    assert "0.5513" in md and "chưa có số" in md
    sources = json.loads((out / "sources.json").read_text(encoding="utf-8"))
    o2 = next(f for f in sources["files"] if f["id"] == "o2")
    assert o2["status"] == "read" and "threshold" in o2["keys"]
    assert "params" in sources
    assert not (out / "bao_cao_cuoi_FA26AI71.docx").exists()
