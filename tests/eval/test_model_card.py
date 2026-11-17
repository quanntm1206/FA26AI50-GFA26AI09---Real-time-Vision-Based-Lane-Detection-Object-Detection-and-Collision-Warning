"""Tests of scripts/eval/model_card.py: numbers computed by hand.

No GPU, no ultralytics / onnx / onnxruntime, no images, no network; only the standard library and pytest. Files are written under tmp_path,
except one read-only check of the registry that ships in the repo. The end-to-end test runs main() on a registry of geometric rows (no
model file), so no heavy import is reached, and passes --no-png.
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import model_card as mc  # noqa: E402


# ---------------------------------------------------------------- percentile / latency

def test_percentile_linear_interpolation():
    v = [4, 1, 3, 2]
    assert mc.percentile(v, 0) == 1
    assert mc.percentile(v, 100) == 4
    assert mc.percentile(v, 50) == pytest.approx(2.5)  # position 1.5 between 2 and 3
    assert mc.percentile(v, 95) == pytest.approx(3.85)  # position 2.85 between 3 and 4


def test_percentile_edge_cases():
    assert mc.percentile([], 50) is None
    assert mc.percentile([7.0], 95) == 7.0
    assert mc.percentile([1, None, float("nan"), "x", 3], 50) == pytest.approx(2.0)  # only 1 and 3 count
    with pytest.raises(ValueError):
        mc.percentile([1, 2], 101)


def test_latency_stats_positive_only():
    s = mc.latency_stats([0.0, 10, 20, 30, 40], positive_only=True)
    assert s["n"] == 4
    assert s["p50"] == pytest.approx(25.0)
    assert s["p95"] == pytest.approx(38.5)  # position 2.85 between 30 and 40
    assert mc.latency_stats([0, 0], positive_only=True) == {"n": 0, "p50": None, "p95": None}
    assert mc.latency_stats([0, 10])["n"] == 2


def test_time_loop_counts_calls_and_syncs():
    calls, syncs = [], []
    out = mc.time_loop(lambda: calls.append(1), warmup=3, runs=5, sync=lambda: syncs.append(1))
    assert len(calls) == 8  # 3 warm-up + 5 timed
    assert len(syncs) == 6  # once after the warm-up, once per timed run
    assert len(out) == 5 and all(t >= 0 for t in out)
    assert len(mc.time_loop(lambda: None, 0, 2)) == 2


def test_read_positive_column(tmp_path):
    p = tmp_path / "metrics.csv"
    p.write_text("a,det_ms,b\n1,0.0,x\n2,5.5,y\n3,,z\n4,abc,w\n5,2.5,v\n6,-1,u\n", encoding="utf-8")
    assert mc.read_positive_column(p, "det_ms") == [5.5, 2.5]
    assert mc.read_positive_column(p, "no_such_column") == []


def test_phone_latency_pools_runs_and_reports_missing(tmp_path):
    r1, r2, r3 = tmp_path / "mainF13_r1", tmp_path / "mainF13_r2", tmp_path / "mainF13_r3"
    r1.mkdir()
    r2.mkdir()  # r3 is not created
    (r1 / "metrics.csv").write_text("det_ms,lane_infer_ms\n10,\n20,0\n0,5\n", encoding="utf-8")
    (r2 / "metrics.csv").write_text("det_ms,lane_infer_ms\n30,\n40,\n", encoding="utf-8")
    res = mc.phone_latency([r1, r2, r3], "det_ms")
    assert res["n"] == 4
    assert res["p50"]["value"] == pytest.approx(25.0)
    assert res["p95"]["value"] == pytest.approx(38.5)
    assert [x["run"] for x in res["per_run"]] == ["mainF13_r1", "mainF13_r2"]
    assert res["per_run"][0]["p50"] == pytest.approx(15.0)
    assert len(res["missing"]) == 1 and "mainF13_r3" in res["missing"][0]
    lane = mc.phone_latency([r1, r2], "lane_infer_ms")
    assert lane["n"] == 1 and lane["p50"]["value"] == 5.0
    none = mc.phone_latency([r3], "det_ms")
    assert none["p50"]["value"] is None and "not found" in none["p50"]["reason"]


# ---------------------------------------------------------------- parameters / GFLOPs

def test_count_initializer_elements_on_mock_graph():
    inits = [SimpleNamespace(dims=[64, 3, 7, 7]), SimpleNamespace(dims=[64]), SimpleNamespace(dims=[])]
    assert mc.count_initializer_elements(inits) == {"tensors": 3, "elements": 64 * 3 * 7 * 7 + 64 + 1}  # 9408 + 64 + 1
    assert mc.count_initializer_elements([]) == {"tensors": 0, "elements": 0}
    assert mc.count_initializer_elements([SimpleNamespace(dims=[5, 0])])["elements"] == 0


def test_scale_gflops_by_pixel_count():
    assert mc.scale_gflops(6.0, (640, 640), (640, 640)) == pytest.approx(6.0)
    assert mc.scale_gflops(6.0, (640, 640), (544, 960)) == pytest.approx(6.0 * 544 * 960 / (640 * 640))  # 7.65
    assert mc.scale_gflops(6.0, (640, 640), (544, 960)) == pytest.approx(7.65)
    assert mc.scale_gflops(None, (640, 640), (544, 960)) is None


def test_parse_ultralytics_info():
    r = mc.parse_ultralytics_info((225, 2591790, 0, 6.5))
    assert r == {"layers": 225, "params": 2591790, "gradients": 0, "gflops_640": 6.5}
    assert mc.parse_ultralytics_info(None) is None
    assert mc.parse_ultralytics_info((1, 2, 3)) is None


# ---------------------------------------------------------------- ratio / delta / wording

def test_ratio_and_ratio_cell():
    assert mc.ratio(10, 2) == 5.0
    assert mc.ratio(10, 0) is None
    assert mc.ratio(None, 2) is None
    assert mc.ratio(0, 2) == 0.0
    assert mc.ratio_cell(mc.mcell(11.0), mc.mcell(2.0))["value"] == pytest.approx(5.5)
    zero = mc.ratio_cell(mc.mcell(0), mc.mcell(0))
    assert zero["value"] is None and zero["reason"].startswith("n/a")
    miss = mc.ratio_cell(mc.ncell("x"), mc.mcell(2.0))
    assert miss["value"] is None and not miss["reason"].startswith("n/a")


def test_delta_ci_excludes_zero_phone_worse():
    d = mc.delta_with_ci(0.60, 0.50, [0.58, 0.62], [0.48, 0.52], higher_is_better=True)
    assert d["delta"] == pytest.approx(-0.10)
    # half-width of [0.58, 0.62] is 0.02, of [0.48, 0.52] is 0.02: combined sqrt(0.02^2 + 0.02^2) = 0.028284
    hw = (0.02**2 + 0.02**2) ** 0.5
    assert d["ci95"][0] == pytest.approx(-0.10 - hw)
    assert d["ci95"][1] == pytest.approx(-0.10 + hw)
    assert d["verdict"] == "phone worse"


def test_delta_ci_contains_zero_is_no_clear_difference():
    d = mc.delta_with_ci(0.60, 0.58, [0.55, 0.65], [0.53, 0.63])
    # half-widths 0.05 and 0.05, combined 0.070711, delta -0.02 -> CI [-0.0907, 0.0507]
    assert d["delta"] == pytest.approx(-0.02)
    assert d["ci95"][0] < 0 < d["ci95"][1]
    assert d["verdict"] == "no clear difference"
    assert mc.describe_delta(d) == "no clear difference (delta -2.0 points, 95% CI -9.1 to +5.1)"


def test_delta_lower_is_better_and_phone_better():
    worse = mc.delta_with_ci(0.08, 0.10, [0.07, 0.09], [0.09, 0.11], higher_is_better=False)  # AbsRel up = worse
    assert worse["verdict"] == "phone worse"
    assert worse["ci95"][0] > 0
    better = mc.delta_with_ci(0.10, 0.08, [0.09, 0.11], [0.07, 0.09], higher_is_better=False)
    assert better["verdict"] == "phone better"


def test_delta_without_ci_or_value():
    d = mc.delta_with_ci(0.38, 0.34, None, None)
    assert d["verdict"] == "no CI in source" and d["ci95"] is None
    assert d["delta"] == pytest.approx(-0.04)
    assert mc.describe_delta(d) == "-4.0 points (no CI in source)"
    one = mc.delta_with_ci(0.38, 0.34, [0.3, 0.4], None)
    assert one["verdict"] == "no CI in source"
    nm = mc.delta_with_ci(None, 0.34)
    assert nm["delta"] is None and nm["verdict"] == mc.NOT_MEASURED
    assert mc.describe_delta(nm) == mc.NOT_MEASURED


def test_describe_delta_with_ci_excluding_zero():
    d = mc.delta_with_ci(0.60, 0.50, [0.59, 0.61], [0.49, 0.51])  # half-widths 0.01 -> combined 0.014142
    assert mc.describe_delta(d) == "-10.0 points, 95% CI -11.4 to -8.6 (phone worse)"


def test_loss_points_sign():
    d = mc.delta_with_ci(0.60, 0.50, None, None)
    assert mc.loss_points(d, True) == pytest.approx(10.0)  # accuracy fell by 10 points
    r = mc.delta_with_ci(0.08, 0.10, None, None)
    assert mc.loss_points(r, False) == pytest.approx(2.0)  # AbsRel rose by 2 points = 2 points lost
    assert mc.loss_points(mc.delta_with_ci(None, 1), True) is None


# ---------------------------------------------------------------- paths / registry

def test_resolve_path():
    assert mc.resolve_path("D:/FA26AI71_d4/x.pt", posix=True) == "/mnt/d/FA26AI71_d4/x.pt"
    assert mc.resolve_path("E:\\adastest_data\\m.onnx", posix=True) == "/mnt/e/adastest_data/m.onnx"
    assert mc.resolve_path("D:/a/b", posix=False) == "D:/a/b"
    assert mc.resolve_path("scripts/eval/x.py", posix=True) == "scripts/eval/x.py"
    assert mc.resolve_path("/mnt/d/a", posix=True) == "/mnt/d/a"


def _reg_row(i, part, role):
    return {"id": i, "part": part, "role": role, "arch": "a", "input_hw": [320, 800], "precision": "p", "backend": "b", "path": "x", "source": "s"}


def test_validate_registry():
    good = {"rows": [_reg_row("a", "lane", "pc_best"), _reg_row("b", "lane", "phone_default")]}
    assert mc.validate_registry(good) == []
    assert mc.validate_registry({"rows": []}) == ["registry has no rows"]
    assert mc.validate_registry([]) == ["registry has no rows"]
    two = {"rows": [_reg_row("a", "lane", "pc_best"), _reg_row("b", "lane", "pc_best"), _reg_row("c", "lane", "phone_default")]}
    assert any("exactly one pc_best" in p for p in mc.validate_registry(two))
    no_phone = {"rows": [_reg_row("a", "lane", "pc_best")]}
    assert any("phone_default" in p for p in mc.validate_registry(no_phone))
    dup = {"rows": [_reg_row("a", "lane", "pc_best"), _reg_row("a", "lane", "phone_default")]}
    assert any("duplicate id" in p for p in mc.validate_registry(dup))
    bad = _reg_row("a", "audio", "king")
    bad["input_hw"] = [0, 5]
    del bad["source"]
    probs = " ".join(mc.validate_registry({"rows": [bad]}))
    assert "part" in probs and "role" in probs and "input_hw" in probs and "no source" in probs


def test_shipped_registry_is_valid_and_cites_sources():
    reg = json.loads((ROOT / "scripts" / "eval" / "models_registry.json").read_text(encoding="utf-8"))
    assert mc.validate_registry(reg) == []
    ids = [r["id"] for r in reg["rows"]]
    assert len(ids) == 8
    for r in reg["rows"]:
        assert r["source"].strip(), r["id"]
        if r.get("expected_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", r["expected_sha256"]), r["id"]
        if r["part"] == "range":
            assert r["params_from"]["kind"] == "none" and "no learned weights" in r["params_from"]["reason"]
    d1 = next(r for r in reg["rows"] if r["id"] == "object_d1_pc")
    assert d1["expected_sha256"] == "f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"
    assert d1["input_hw"] == [960, 960]
    e5 = next(r for r in reg["rows"] if r["id"] == "object_e5_db_phone")
    assert e5["input_hw"] == [544, 960] and e5["path"].endswith("D-b_544x960_float16.tflite")


def test_collect_not_measured():
    obj = {"a": mc.ncell("input missing"), "b": mc.ncell("n/a: does not apply"), "c": {"missing": ["p1 not found"], "mean": 1},
           "d": [mc.mcell(1.0)], "e": {"k": mc.ncell("deep")}}
    assert mc.collect_not_measured(obj) == [("a", "input missing"), ("c.missing", "p1 not found"), ("e.k", "deep")]


# ---------------------------------------------------------------- comparisons and summary

def _cell(v):
    return mc.mcell(v) if v is not None else mc.ncell("x")


def _row(i, part, role, params=None, gflops=None, size=None, acc=None, ci=None, lat_pc=None, lat_phone=None, m5095=None):
    return {
        "id": i, "part": part, "role": role, "params": _cell(params), "gflops": _cell(gflops), "file": {"size_mb": _cell(size)},
        "latency_pc": {"p50": _cell(lat_pc), "p95": mc.ncell("x")}, "latency_phone": {"p50": _cell(lat_phone), "p95": mc.ncell("x")},
        "accuracy": {"primary": mc.mcell(acc, ci) if acc is not None else mc.ncell("x"), "map50_95": _cell(m5095) if m5095 is not None else None,
                     "a73": None},
    }


def test_build_comparisons_ratios_and_deltas():
    pc = _row("pc", "object", "pc_best", params=10_000_000, gflops=20.0, size=20.0, acc=0.60, ci=[0.59, 0.61], lat_pc=12.0, m5095=0.38)
    ph = _row("ph", "object", "phone_default", params=2_500_000, gflops=8.0, size=5.0, acc=0.50, ci=[0.49, 0.51], lat_phone=48.0, m5095=0.34)
    comps = mc.build_comparisons([pc, ph])
    assert len(comps) == 1
    c = comps[0]
    assert c["pc_id"] == "pc" and c["phone_id"] == "ph" and c["phone_role"] == "phone_default"
    assert c["params_ratio"]["value"] == pytest.approx(4.0)
    assert c["gflops_ratio"]["value"] == pytest.approx(2.5)
    assert c["size_ratio"]["value"] == pytest.approx(4.0)
    assert c["latency_ratio_pc_over_phone"]["value"] == pytest.approx(0.25)
    assert c["accuracy_delta"]["verdict"] == "phone worse"
    assert c["accuracy_delta"]["delta"] == pytest.approx(-0.10)
    assert c["map50_95_delta"]["delta"] == pytest.approx(-0.04)
    assert c["map50_95_delta"]["verdict"] == "no CI in source"


def test_summary_has_five_lines_with_the_numbers():
    pc = _row("pc", "object", "pc_best", params=10_000_000, gflops=20.0, acc=0.60, ci=[0.59, 0.61], lat_pc=12.0, m5095=0.38)
    ph = _row("ph", "object", "phone_default", params=2_500_000, gflops=8.0, acc=0.50, ci=[0.49, 0.51], lat_phone=48.0, m5095=0.34)
    rows = [pc, ph]
    system = {"fps_0_5min": mc.mcell(14.44), "warn_rate_5_20min": mc.mcell(12.17)}
    lines = mc.summary_lines(mc.build_comparisons(rows), rows, system, 3)
    assert len(lines) == 5
    assert "~14 FPS" in lines[0]
    assert "4.0 times smaller in parameters" in lines[0]
    assert "2.5 times fewer GFLOPs" in lines[0]
    assert "loses 10.0 mAP50 points" in lines[0]
    assert "mAP50-95 is 4.0 points lower" in lines[0]
    assert lines[1].startswith("Lane: no phone row")
    assert lines[2].startswith("Range: no phone row")
    assert "p50 48.0 ms" in lines[3] and "p50 12.0 ms" in lines[3] and "14.44 FPS" in lines[3]
    assert "3 items are not measured" in lines[4]


def test_summary_with_everything_not_measured_still_has_five_lines():
    rows = [_row("pc", "lane", "pc_best"), _row("ph", "lane", "phone_default")]
    lines = mc.summary_lines(mc.build_comparisons(rows), rows, {}, 0)
    assert len(lines) == 5
    assert "unmeasured" in lines[1]


def test_summary_phone_larger_and_no_clear_difference():
    pc = _row("pc", "object", "pc_best", params=1_000_000, gflops=2.0, acc=0.60, ci=[0.55, 0.65])
    ph = _row("ph", "object", "phone_default", params=2_000_000, gflops=4.0, acc=0.58, ci=[0.53, 0.63])
    rows = [pc, ph]
    line = mc.summary_lines(mc.build_comparisons(rows), rows, {}, 0)[0]
    assert "2.0 times larger in parameters" in line
    assert "2.0 times more GFLOPs" in line
    assert "no clear difference in mAP50" in line


# ---------------------------------------------------------------- end to end (geometric rows only)

def test_main_end_to_end_on_geometric_rows(tmp_path):
    code = tmp_path / "Est.kt"
    code.write_text("// geometric estimator\n", encoding="utf-8")
    base = {"arch": "geometry", "input_hw": [1, 1], "precision": "float64", "backend": "cpu", "path": str(code), "artifact": "code",
            "params_from": {"kind": "none", "reason": "geometric, no learned weights"}, "pc_measure": None,
            "pc_measure_reason": "n/a: geometric code", "source": "tmp test"}
    rows = [
        {**base, "id": "fuc", "part": "range", "role": "pc_best", "phone_latency_column": None, "phone_latency_reason": "n/a: PC reference",
         "eval_key": "range_fuc"},
        {**base, "id": "app", "part": "range", "role": "phone_default", "phone_latency_column": None, "phone_latency_reason": "no timer",
         "eval_key": "range_app"},
    ]
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    eval_root = tmp_path / "eval"
    eval_root.mkdir()
    kitti = {"ranges": {
        "fuc": {"vs_gt": {"abs_rel": 0.08, "abs_rel_ci95": [0.07, 0.09]}},
        "app": {"vs_gt": {"abs_rel": 0.10, "abs_rel_ci95": [0.09, 0.11]}, "vs_fuc": {"abs_rel": 0.05, "abs_rel_ci95": [0.04, 0.06]}},
    }}
    (eval_root / "kitti_layer_a.json").write_text(json.dumps(kitti), encoding="utf-8")
    fps = tmp_path / "app_fps_v1.json"
    fps.write_text(json.dumps({"variants": {"F13": {"fps_0_5min_mean": 14.4, "warn_rate_5_20min_mean": 12.1, "det_rate_5_20min_mean": 6.7,
                                                      "runs": [{"dir": "mainF13_r1", "fps_0_5min": 14.4, "warn_rate_5_20min": 12.2}]}}}),
                   encoding="utf-8")
    out = tmp_path / "out"
    rc = mc.main(["--registry", str(reg), "--out-dir", str(out), "--eval-root", str(eval_root), "--runs-root", str(tmp_path / "runs"),
                  "--app-fps-json", str(fps), "--no-png"])
    assert rc == 0
    card = json.loads((out / "phone_vs_pc_models.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in card["rows"]] == ["fuc", "app"]
    assert card["params"]["measure_pc"] is False and "params" in card
    assert card["rows"][0]["file"]["sha256"] and card["rows"][0]["file"]["size_mb"]["reason"].startswith("n/a")
    c = card["comparisons"][0]
    assert c["accuracy_delta"]["verdict"] == "phone worse"
    assert c["accuracy_delta"]["delta"] == pytest.approx(0.02)
    assert c["params_ratio"]["value"] is None and c["params_ratio"]["reason"].startswith("n/a")
    assert card["phone_system"]["fps_0_5min"]["value"] == 14.4
    assert len(card["summary"]) == 5
    assert card["chart"] == {"written": False, "reason": "--no-png"}
    assert any("range_app.json" in x["reason"] for x in card["not_measured"])  # no a73 runs in tmp
    md = (out / "phone_vs_pc_models.md").read_text(encoding="utf-8")
    assert "## Range estimation" in md and "## Summary" in md
    assert len(re.findall(r"^[1-5]\. ", md, flags=re.M)) == 5
    assert "AbsRel 0.100 (0.090 to 0.110)" in md


def test_main_exits_2_on_bad_registry(tmp_path):
    assert mc.main(["--registry", str(tmp_path / "missing.json"), "--out-dir", str(tmp_path / "o")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"rows": [{"id": "x"}]}), encoding="utf-8")
    assert mc.main(["--registry", str(bad), "--out-dir", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()



# ---------------------------------------------------------------- lane: delta against the PC teacher (agree - 1.0)

def _lane_pair(phone_a73=None, phone_primary=None):
    """CLRNet teacher row (agrees with itself at 1.0) and a phone student row, as row_accuracy builds them."""
    pc = _row("clrnet", "lane", "pc_best")
    pc["accuracy"] = {"primary": mc.mcell(1.0, [1.0, 1.0]), "map50_95": None, "a73": None, "a73_primary": mc.mcell(1.0, [1.0, 1.0])}
    ph = _row("student", "lane", "phone_default")
    ph["accuracy"] = {"primary": phone_primary or mc.ncell("E:/x/lane_layer_a.json not found"), "map50_95": None, "a73": None,
                      "a73_primary": phone_a73}
    return pc, ph


def test_lane_a73_delta_is_agree_minus_one_with_the_phone_ci():
    pc, ph = _lane_pair(phone_a73=mc.mcell(0.85, [0.83, 0.87]))
    c = mc.build_comparisons([pc, ph])[0]
    d = c["a73_fidelity_delta"]
    assert d["label"] == "fidelity to the PC teacher on A73"
    assert d["delta"] == pytest.approx(-0.15)                     # 0.85 - 1.0
    assert d["ci95"] == [pytest.approx(-0.17), pytest.approx(-0.13)]   # half-width 0.02 of the phone CI, the teacher CI [1, 1] adds 0
    assert d["verdict"] == "phone worse"
    assert d["text"] == "-15.0 points, 95% CI -17.0 to -13.0 (phone worse)"
    assert c["accuracy_delta"]["verdict"] == mc.NOT_MEASURED       # CULane VAL agree does not exist yet


def test_lane_delta_lines_name_both_deltas_and_the_reason():
    pc, ph = _lane_pair(phone_a73=mc.mcell(0.85, [0.83, 0.87]))
    c = mc.build_comparisons([pc, ph])[0]
    lines = mc.delta_lines("lane", c)
    assert len(lines) == 2
    assert lines[0] == "- agree delta on CULane VAL (phone minus PC): not measured (E:/x/lane_layer_a.json not found)."
    assert lines[1].startswith("- agree delta, fidelity to the PC teacher on A73 (phone minus PC;")
    assert "agrees with itself at 1.0 by definition" in lines[1]
    assert lines[1].endswith("-15.0 points, 95% CI -17.0 to -13.0 (phone worse).")
    assert "not measured: " not in " ".join(lines[1:])


def test_lane_delta_lines_with_a_measured_culane_agree():
    pc, ph = _lane_pair(phone_a73=mc.mcell(0.85, [0.83, 0.87]), phone_primary=mc.mcell(0.95, [0.94, 0.96]))
    lines = mc.delta_lines("lane", mc.build_comparisons([pc, ph])[0])
    assert lines[0] == "- agree delta on CULane VAL (phone minus PC): -5.0 points, 95% CI -6.0 to -4.0 (phone worse)."


def test_lane_a73_delta_not_measured_when_the_phone_has_no_g3_frame():
    pc, ph = _lane_pair(phone_a73=mc.ncell("g3_frame.json not found"))
    c = mc.build_comparisons([pc, ph])[0]
    assert c["a73_fidelity_delta"]["verdict"] == mc.NOT_MEASURED
    assert c["a73_fidelity_delta"]["reason"] == "g3_frame.json not found"
    assert mc.delta_lines("lane", c)[1].endswith("not measured (g3_frame.json not found).")


def test_object_and_range_keep_a_single_delta_line():
    pc = _row("pc", "object", "pc_best", acc=0.60, ci=[0.59, 0.61])
    ph = _row("ph", "object", "phone_default", acc=0.50, ci=[0.49, 0.51])
    c = mc.build_comparisons([pc, ph])[0]
    assert c["a73_fidelity_delta"] is None
    assert mc.delta_lines("object", c) == ["- mAP50 delta (phone minus PC): -10.0 points, 95% CI -11.4 to -8.6 (phone worse)."]


def test_summary_lane_line_uses_the_a73_fidelity_when_culane_is_not_measured():
    pc, ph = _lane_pair(phone_a73=mc.mcell(0.85, [0.83, 0.87]))
    rows = [pc, ph]
    lines = mc.summary_lines(mc.build_comparisons(rows), rows, {}, 0)
    assert len(lines) == 5
    assert "has an unmeasured agree loss on CULane VAL" in lines[1]
    assert "loses 15.0 agree points on the A73 clip (fidelity to the PC teacher on A73)" in lines[1]


def test_g3_segments_flags_by_hand():
    rows = [{"video_ms": 0, "left": True, "right": True}, {"video_ms": 61000, "left": True, "right": False},
            {"video_ms": 5}, {"left": True, "right": True}, "junk", {"video_ms": 119999, "left": False, "right": False}]
    assert mc.g3_segments_flags(rows) == ([0, 1, 1], [1.0, 0.0, 0.0])
    assert mc.g3_segments_flags(None) == ([], [])


def _write_g3(eval_root, run, rate, ok):
    """g3_frame.json with two frames in one 60 s segment that both agree (ok) or both disagree, so the bootstrap CI is [rate, rate]."""
    d = Path(eval_root) / "a73" / run
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"seq": i, "video_ms": 1000 * i, "left": True, "right": ok} for i in (1, 2)]
    (d / "g3_frame.json").write_text(json.dumps({"n": 2, "agree_rate": rate, "rows": rows}), encoding="utf-8")


def test_lane_a73_cell_mean_of_runs_and_ci_of_bounds(tmp_path):
    _write_g3(tmp_path, "mainF13_r1", 1.0, True)
    _write_g3(tmp_path, "mainF13_r2", 0.0, False)
    c = mc.lane_a73_cell(tmp_path, ["mainF13_r1", "mainF13_r2", "mainF13_r3"])
    assert c["value"] == pytest.approx(0.5)
    assert c["ci95"] == [pytest.approx(0.5), pytest.approx(0.5)]       # per-run CIs [1, 1] and [0, 0]
    assert [x["run"] for x in c["per_run"]] == ["mainF13_r1", "mainF13_r2"]
    assert len(c["missing"]) == 1 and "mainF13_r3" in c["missing"][0]
    assert "not a pooled CI" in c["note"]


def test_lane_a73_cell_without_files_says_why(tmp_path):
    c = mc.lane_a73_cell(tmp_path, ["mainF13_r1"])
    assert c["value"] is None and "not found" in c["reason"] and "mainF13_r1" in c["reason"]
    assert mc.lane_a73_cell(tmp_path, [])["reason"] == "no phone runs given"


def test_row_accuracy_for_the_lane_rows(tmp_path):
    _write_g3(tmp_path, "mainF13_r1", 0.0, False)
    student = mc.row_accuracy({"id": "s", "part": "lane", "eval_key": "lane_student"}, tmp_path, ["mainF13_r1"])
    assert student["primary"]["value"] is None and "lane_layer_a.json" in student["primary"]["reason"]
    assert student["a73_primary"]["value"] == 0.0 and student["a73_primary"]["ci95"] == [0.0, 0.0]
    assert "CLRNet teacher on the PC" in student["a73"]["metric"]
    teacher = mc.row_accuracy({"id": "t", "part": "lane", "eval_key": "lane_teacher"}, tmp_path, ["mainF13_r1"])
    assert teacher["a73_primary"]["value"] == 1.0 and teacher["a73_primary"]["ci95"] == [1.0, 1.0]
    other = mc.row_accuracy({"id": "o", "part": "lane", "eval_key": "lane_none"}, tmp_path, ["mainF13_r1"])
    assert other["a73_primary"] is None


def test_main_writes_the_lane_deltas_to_json_and_markdown(tmp_path):
    code = tmp_path / "Lane.kt"
    code.write_text("// lane\n", encoding="utf-8")
    base = {"part": "lane", "arch": "net", "input_hw": [320, 800], "precision": "p", "backend": "b", "path": str(code), "artifact": "code",
            "params_from": {"kind": "none", "reason": "no weights in this test"}, "pc_measure": None, "pc_measure_reason": "n/a: test",
            "source": "tmp test", "phone_latency_column": None, "phone_latency_reason": "n/a: test"}
    rows = [{**base, "id": "clrnet", "role": "pc_best", "eval_key": "lane_teacher"},
            {**base, "id": "student", "role": "phone_default", "eval_key": "lane_student"}]
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    eval_root = tmp_path / "eval"
    _write_g3(eval_root, "mainF13_r1", 1.0, True)
    _write_g3(eval_root, "mainF13_r2", 0.0, False)
    out = tmp_path / "out"
    rc = mc.main(["--registry", str(reg), "--out-dir", str(out), "--eval-root", str(eval_root), "--runs-root", str(tmp_path / "runs"),
                  "--phone-runs", "mainF13_r1,mainF13_r2", "--app-fps-json", str(tmp_path / "no_fps.json"), "--no-png"])
    assert rc == 0
    card = json.loads((out / "phone_vs_pc_models.json").read_text(encoding="utf-8"))
    c = card["comparisons"][0]
    assert c["a73_fidelity_delta"]["delta"] == pytest.approx(-0.5)
    assert c["a73_fidelity_delta"]["label"] == "fidelity to the PC teacher on A73"
    assert c["accuracy_delta"]["verdict"] == "not measured"
    md = (out / "phone_vs_pc_models.md").read_text(encoding="utf-8")
    assert "- agree delta on CULane VAL (phone minus PC): not measured (" in md
    assert "lane_layer_a.json" in md.split("agree delta on CULane VAL")[1].split("\n")[0]
    assert "- agree delta, fidelity to the PC teacher on A73 (phone minus PC;" in md
    assert "-50.0 points, 95% CI -50.0 to -50.0 (phone worse)" in md
    assert "agree delta (phone minus PC): not measured" not in md
