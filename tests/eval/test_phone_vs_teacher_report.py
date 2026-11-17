"""Tests of scripts/eval/phone_vs_teacher_report.py: gates, largest gap, Spearman and the whole report on tiny hand-made inputs.

No GPU, no network, no images; every file is written under tmp_path. The chart needs matplotlib and is not drawn here (--no-png).
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import phone_vs_teacher_report as rp  # noqa: E402


# ---------------------------------------------------------------- gates

def test_gate_min_margin_boundary_pass_and_fail():
    assert rp.gate_min_margin(0.80, 0.82, 0.02) == "PASS"      # exactly default - margin
    assert rp.gate_min_margin(0.85, 0.82, 0.02) == "PASS"
    assert rp.gate_min_margin(0.79, 0.82, 0.02) == "FAIL"


def test_gate_min_margin_missing_is_not_evaluable():
    assert rp.gate_min_margin(None, 0.82, 0.02) == "not evaluable"
    assert rp.gate_min_margin(0.8, None, 0.02) == "not evaluable"


def test_gate_max_ratio_boundary_pass_and_fail():
    assert rp.gate_max_ratio(0.11, 0.10, 1.10) == "PASS"      # exactly default x 1.10
    assert rp.gate_max_ratio(0.05, 0.10, 1.10) == "PASS"
    assert rp.gate_max_ratio(0.12, 0.10, 1.10) == "FAIL"
    assert rp.gate_max_ratio(0.0, 0.0, 1.10) == "PASS"
    assert rp.gate_max_ratio(0.001, 0.0, 1.10) == "FAIL"


def test_gate_max_ratio_missing_is_not_evaluable():
    assert rp.gate_max_ratio(None, 0.1, 1.1) == "not evaluable"
    assert rp.gate_max_ratio(0.1, None, 1.1) == "not evaluable"


def test_combine_verdicts():
    assert rp.combine_verdicts(["PASS", "PASS"]) == "PASS"
    assert rp.combine_verdicts(["PASS", "not evaluable"]) == "not evaluable"
    assert rp.combine_verdicts(["not evaluable", "FAIL"]) == "FAIL"
    assert rp.combine_verdicts([]) == "not evaluable"


def test_apply_validity_only_descriptive_blocks_the_gate():
    assert rp.apply_validity("PASS", "descriptive only") == "not evaluable"
    assert rp.apply_validity("FAIL", "descriptive only") == "not evaluable"
    assert rp.apply_validity("PASS", "valid") == "PASS"
    assert rp.apply_validity("FAIL", "not computable") == "FAIL"


# ---------------------------------------------------------------- gaps

def test_largest_gap_names_the_action():
    g = rp.largest_gap({"capacity": 0.04, "quantization_runtime": 0.003, "a73_domain": 0.48, "class_distance": 0.098})
    assert g["name"] == "a73_domain"
    assert g["value"] == pytest.approx(0.48)
    assert g["action"].startswith("fine-tune on A73")
    assert rp.largest_gap({"capacity": 0.2, "quantization_runtime": 0.1})["action"] == "distill / larger model"
    assert rp.largest_gap({"quantization_runtime": 0.3, "class_distance": 0.1})["action"] == "fp16 / QAT"
    assert rp.largest_gap({"capacity": 0.1, "class_distance": 0.3})["action"] == "oversampling"


def test_largest_gap_skips_missing_and_non_positive_and_keeps_first_tie():
    g = rp.largest_gap({"capacity": None, "quantization_runtime": -0.2, "a73_domain": 0.1, "class_distance": 0.1})
    assert g["name"] == "a73_domain"
    none = rp.largest_gap({"capacity": None, "quantization_runtime": 0.0, "a73_domain": -1.0})
    assert none == {"name": None, "value": None, "action": None}


def test_signed_loss_direction():
    assert rp.signed_loss(0.85, 0.40, True) == pytest.approx(0.45)      # fidelity fell on A73
    assert rp.signed_loss(0.05, 0.10, False) == pytest.approx(0.05)     # AbsRel rose on A73
    assert rp.signed_loss(0.05, 0.03, False) == pytest.approx(-0.02)
    assert rp.signed_loss(None, 0.3, True) is None


def test_worst_cell_gap_skips_small_cells():
    values = {"a": 0.9, "b": 0.7, "c": 0.5}
    ns = {"a": 100, "b": 100, "c": 5}
    name, gap = rp.worst_cell_gap(values, ns, 0.8, True)
    assert name == "b" and gap == pytest.approx(0.1)
    name, gap = rp.worst_cell_gap({"x": 0.06, "y": 0.09}, {"x": 50, "y": 50}, 0.05, False)
    assert name == "y" and gap == pytest.approx(0.04)
    assert rp.worst_cell_gap(values, ns, None, True) == (None, None)
    assert rp.worst_cell_gap({"a": None}, {"a": 100}, 0.5, True) == (None, None)


# ---------------------------------------------------------------- statistics

def test_spearman_hand_values():
    assert rp.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rp.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert rp.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(3 / 10 ** 0.5)   # ranks 1, 2.5, 2.5, 4 vs 1..4
    assert rp.spearman([1, 2], [1, 2]) is None
    assert rp.spearman([1, 1, 1], [1, 2, 3]) is None


def test_rankdata_ties_get_average_rank():
    assert list(rp.rankdata([5, 1, 5, 3])) == [3.5, 1.0, 3.5, 2.0]


def test_validity_status_threshold():
    assert rp.validity_status(0.5) == "valid"
    assert rp.validity_status(0.49) == "descriptive only"
    assert rp.validity_status(None) == "not computable"


def test_segment_bootstrap_ci_constant_and_extreme():
    assert rp.segment_bootstrap_ci([0, 0, 1, 1], [1, 1, 1, 1]) == [1.0, 1.0]
    assert rp.segment_bootstrap_ci([], []) is None
    lo, hi = rp.segment_bootstrap_ci([0, 0, 1, 1], [1, 1, 0, 0])      # segment rates 1 and 0, equal size
    assert lo == 0.0 and hi == 1.0


# ---------------------------------------------------------------- cells

def test_mean_cell_mean_and_ci_of_bounds():
    a = rp.cell(0.2, ["a.json"], ci=[0.1, 0.3])
    b = rp.cell(0.4, ["b.json"], ci=[0.3, 0.5])
    m = rp.mean_cell([a, b])
    assert m["value"] == pytest.approx(0.3)
    assert m["ci95"] == [pytest.approx(0.2), pytest.approx(0.4)]
    assert m["n"] == 2 and m["sources"] == ["a.json", "b.json"]


def test_mean_cell_skips_missing_and_all_missing_says_why():
    a = rp.cell(0.2, ["a.json"], ci=[0.1, 0.3])
    miss = rp.missing("no valid range", ["b.json"])
    m = rp.mean_cell([a, miss])
    assert m["value"] == pytest.approx(0.2) and m["n"] == 1 and m["n_total"] == 2
    assert m["ci95"] == [pytest.approx(0.1), pytest.approx(0.3)]
    none = rp.mean_cell([miss, miss])
    assert none["value"] is None and none["status"] == "not measured" and "no valid range" in none["reason"]
    assert rp.mean_cell([])["value"] is None


def test_num_rejects_bool_nan_and_text():
    assert rp.num(True) is None and rp.num(float("nan")) is None and rp.num("0.3") is None and rp.num(None) is None
    assert rp.num(3) == 3.0


def test_find_key_and_short_sources():
    assert rp.find_key({"a": [{"b": {"x": 1}}]}, "x") == 1
    assert rp.find_key({"a": 1}, "x") is None
    cs = [{"sources": ["d/e/a.json", "d/e/b.json"]}, {"sources": ["d/f/c.json", "d/e/a.json"]}]
    assert rp.short_sources(cs) == "d/e/{a.json,b.json}; d/f/c.json"
    assert rp.short_sources([{"sources": []}]) == "n/a"


def test_fmt_shows_value_ci_and_reason():
    assert rp.fmt(rp.cell(0.5, ["x"], ci=[0.4, 0.6])) == "0.5000 [0.4000, 0.6000]"
    assert rp.fmt(rp.missing("file not found: x.json")) == "not measured (file not found: x.json)"


def test_g3_cell_reads_rate_and_bootstraps_segments(tmp_path):
    rows = [{"seq": 1, "video_ms": 0, "left": True, "right": True}, {"seq": 2, "video_ms": 1000, "left": True, "right": False},
            {"seq": 3, "video_ms": 61000, "left": True, "right": True}, {"seq": 4, "video_ms": 62000, "left": True, "right": True}]
    p = tmp_path / "g3_frame.json"
    p.write_text(json.dumps({"n": 4, "agree_rate": 0.75, "rows": rows}), encoding="utf-8")
    c = rp.g3_cell(rp.load_json(p))
    assert c["value"] == pytest.approx(0.75)
    assert 0.0 <= c["ci95"][0] <= 0.75 <= c["ci95"][1] <= 1.0
    assert c["n"] == 4
    gone = rp.g3_cell(rp.load_json(tmp_path / "nope.json"))
    assert gone["value"] is None and "file not found" in gone["reason"]


def test_load_json_unreadable(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    s = rp.load_json(p)
    assert s["data"] is None and "unreadable json" in s["reason"]


# ---------------------------------------------------------------- whole report on synthetic inputs

CLASS_LIST = list(rp.CLASSES)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def bdd_json(mAP, ap_by_class=None, n_gt=100, ci=None, per_segment=None):
    ap = {c: mAP for c in CLASS_LIST}
    ap.update(ap_by_class or {})
    d = {"summary": {"mAP50": mAP, "AP50": ap, "P_all": 0.8, "R_all": 0.7, "n_gt": {c: n_gt for c in CLASS_LIST},
                     "height_bins": {"<32": {"n_gt": 10, "recall": 0.5}, "32-96": {"n_gt": 10, "recall": 0.7}, ">96": {"n_gt": 10, "recall": 0.9}}},
         "mAP50_ci95": ci or [mAP - 0.02, mAP + 0.02], "images_used": 10}
    if per_segment is not None:
        d["per_segment"] = per_segment
    return d


def kitti_range(vs_gt, vs_fuc, fuc_bins):
    def ref(v, bins):
        return {"abs_rel": v, "abs_rel_ci95": [v - 0.005, v + 0.005], "n": 100,
                "bins": {b: {"abs_rel": bins[b][0], "n": bins[b][1]} for b in rp.RANGE_BINS}}
    flat = {b: (0.1, 100) for b in rp.RANGE_BINS}
    return {"vs_gt": ref(vs_gt, flat), "vs_fuc": ref(vs_fuc, fuc_bins)}


def g3_json(rate):
    return {"n": 2, "agree_rate": rate, "rows": [{"seq": 1, "video_ms": 0, "left": True, "right": True},
                                                  {"seq": 2, "video_ms": 61000, "left": True, "right": False}]}


def a73_run(root, name, mAP, agree, app_abs_rel, v2m=None):
    d = root / "a73" / name
    write(d / "object.json", bdd_json(mAP, n_gt=40))
    write(d / "g3_frame.json", g3_json(agree))
    bins = {b: {"abs_rel": app_abs_rel, "n": 20} for b in rp.RANGE_BINS}
    write(d / "range_app.json", {"abs_rel": app_abs_rel, "abs_rel_ci95": [app_abs_rel - 0.01, app_abs_rel + 0.01], "bins": bins,
                                 "boxes_matched": 50, "matched_without_valid_range": 0})
    if v2m is None:
        write(d / "range_v2m.json", {"abs_rel": None, "abs_rel_ci95": [None, None],
                                     "bins": {b: {"abs_rel": None, "n": 0} for b in rp.RANGE_BINS},
                                     "boxes_matched": 50, "matched_without_valid_range": 50})
    else:
        write(d / "range_v2m.json", {"abs_rel": v2m, "abs_rel_ci95": [v2m - 0.01, v2m + 0.01],
                                     "bins": {b: {"abs_rel": v2m, "n": 20} for b in rp.RANGE_BINS},
                                     "boxes_matched": 50, "matched_without_valid_range": 0})


def make_inputs(tmp_path, f13_map=0.39, per_segment_fid=None, per_segment_acc=None, with_parity=False, f13_sha="bbb"):
    """Synthetic eval folder. Runs F0L (detector sha "aaa") and F13 (detector sha f13_sha; None = no run.json for F13)."""
    root = tmp_path / "eval"
    write(root / "bdd_layer_a" / "teacher_vs_gt.json", bdd_json(0.60))
    write(root / "bdd_layer_a" / "phone_vs_gt.json", bdd_json(0.55, per_segment=per_segment_acc))
    write(root / "bdd_layer_a" / "phone_vs_teacher.json",
          bdd_json(0.85, ap_by_class={"truck": 0.75, "rider": 0.50}, per_segment=per_segment_fid))
    # rider has only 10 pseudo-GT boxes, so it is too small to name as the worst class
    d = json.loads((root / "bdd_layer_a" / "phone_vs_teacher.json").read_text(encoding="utf-8"))
    d["summary"]["n_gt"]["rider"] = 10
    write(root / "bdd_layer_a" / "phone_vs_teacher.json", d)
    fuc_bins = {"0-15": (0.07, 100), "15-30": (0.05, 100), "30-50": (0.04, 100), ">50": (0.09, 5)}
    write(root / "kitti_layer_a.json", {"ranges": {
        "app": kitti_range(0.10, 0.05, fuc_bins),
        "v2m": kitti_range(0.09, 0.054, fuc_bins),
        "fuc": kitti_range(0.08, 0.0, fuc_bins)}})
    a73_run(root, "mainF0L_r1", 0.40, 0.84, 0.10)
    a73_run(root, "mainF13_r1", f13_map, 0.80, 0.11)
    protocol = tmp_path / "protocol.json"
    write(protocol, {"registered_utc": "2026-11-14", "caveat": "fidelity is not correctness",
                     "gates": {"object": "OBJECT GATE TEXT", "lane": "LANE GATE TEXT", "range": "RANGE GATE TEXT"},
                     "error_split": {"fine_tune_rule": "RULE TEXT"}, "teachers": {"object": {"model": "D1", "sha256": "abc"}}})
    group_d = tmp_path / "group_d.json"
    depth = tmp_path / "depth.json"
    if with_parity:
        write(group_d, {"detector_parity_dd": {"gpu": {"A_map_abs_diff": 0.003}, "cpu": {"A_map_abs_diff": 0.001}},
                        "lane_parity": {"rfs": {"all_lanes_match_rate": 0.99}, "student": {"all_lanes_match_rate": 0.90}}})
        write(depth, {"tolerance": {"range_rel": 0.001}, "runs": [{"worst": {"range": 0.0}}, {"worst": {"range": 0.0004}}]})
    runs = tmp_path / "runs"
    for name, sha in (("mainF0L_r1", "aaa"), ("mainF13_r1", f13_sha)):
        if sha is not None:
            write(runs / name / "run.json", {"settings": {"model_sha256": {"detector": sha}}})
    args = ["--eval-root", str(root), "--protocol", str(protocol), "--app-fps", str(tmp_path / "no_fps.json"),
            "--app-test", str(tmp_path / "no_test.json"), "--group-d", str(group_d), "--depth-parity", str(depth),
            "--runs-root", str(runs), "--kitti-replay-json", str(tmp_path / "no_replay.json"), "--kitti-runs", str(tmp_path / "no_kitti"),
            "--dtt", str(tmp_path / "no_dtt"),
            "--out-json", str(tmp_path / "out" / "r.json"), "--out-md", str(tmp_path / "out" / "r.md"), "--no-png"]
    return args


def run_main(args):
    assert rp.main(args) == 0
    out = Path(args[args.index("--out-json") + 1]).parent
    return json.loads((out / "r.json").read_text(encoding="utf-8")), (out / "r.md").read_text(encoding="utf-8")


def test_report_gates_and_error_split_by_hand(tmp_path):
    rep, md = run_main(make_inputs(tmp_path, with_parity=True))
    # layer B
    assert rep["layer_b"]["variants"]["F0L"]["object_map50"]["value"] == pytest.approx(0.40)
    assert list(rep["layer_b"]["variants"]) == ["F0L", "F13"]
    # object gate: 0.39 >= 0.40 - 0.02 on A73; BDD val has no candidate -> overall not evaluable
    rows = {(r["dataset"], r["candidate"]): r for r in rep["gates"]["object"]["rows"]}
    assert rows[("A73", "F13")]["verdict"] == "PASS"
    assert rows[("A73", "F13")]["threshold"] == pytest.approx(0.38)
    assert rows[("BDD val", "any candidate detector")]["verdict"] == "not evaluable"
    assert rep["gates"]["object"]["overall"] == {"F13": "not evaluable"}
    assert rep["gates"]["object"]["rule"] == "OBJECT GATE TEXT"
    # lane gate: 0.80 >= 0.84 - 0.05
    assert rep["gates"]["lane"]["rows"][0]["verdict"] == "PASS"
    assert rep["gates"]["lane"]["rows"][0]["threshold"] == pytest.approx(0.79)
    # range gate: KITTI 0.054 <= 0.05 x 1.10; A73 v2m has no valid range -> not evaluable
    rrows = {r["dataset"]: r for r in rep["gates"]["range"]["rows"]}
    assert rrows["KITTI Tracking"]["verdict"] == "PASS"
    assert rrows["A73 (all runs)"]["verdict"] == "not evaluable"
    assert "matched_without_valid_range = 50 of boxes_matched = 50" in rrows["A73 (all runs)"]["note"]
    assert rep["gates"]["range"]["overall"] == {"v2m": "not evaluable"}
    # error split, object (mAP50)
    o = rep["error_split"]["object"]["components"]
    assert o["capacity"]["value"] == pytest.approx(0.05)
    assert o["quantization_runtime"]["value"] == pytest.approx(0.003)
    assert o["a73_domain"]["value"] == pytest.approx(0.45)
    assert o["a73_domain"]["signed_a73_minus_labeled"] == pytest.approx(-0.45)
    assert o["class_distance"]["value"] == pytest.approx(0.10) and o["class_distance"]["worst_cell"] == "truck"
    assert rep["error_split"]["object"]["largest"]["name"] == "a73_domain"
    # lane: capacity, domain (no lane_layer_a.json) and class are not measured; quantization = 1 - 0.84
    ln = rep["error_split"]["lane"]["components"]
    assert ln["quantization_runtime"]["value"] == pytest.approx(0.16)
    assert "clrnet800_rfs 0.9900" in ln["quantization_runtime"]["how"]
    assert ln["capacity"]["value"] is None and ln["a73_domain"]["value"] is None and ln["class_distance"]["value"] is None
    assert "file not found" in ln["a73_domain"]["reason"]
    assert rep["error_split"]["lane"]["largest"]["name"] == "quantization_runtime"
    # range (AbsRel)
    r = rep["error_split"]["range"]["components"]
    assert r["capacity"]["value"] == pytest.approx(0.02)
    assert r["quantization_runtime"]["value"] == pytest.approx(0.0004)
    assert r["a73_domain"]["value"] == pytest.approx(0.05)
    assert r["class_distance"]["value"] == pytest.approx(0.02) and r["class_distance"]["worst_cell"] == "0-15"
    assert rep["error_split"]["range"]["largest"]["name"] == "a73_domain"
    assert rep["error_split"]["range"]["largest"]["action"].startswith("fine-tune on A73")


def test_missing_inputs_say_not_measured_with_reason(tmp_path):
    rep, md = run_main(make_inputs(tmp_path))
    lane_a = rep["layer_a"]["lane"]["student_vs_teacher"]["agree_rate"]
    assert lane_a["value"] is None and lane_a["status"] == "not measured" and "file not found" in lane_a["reason"]
    assert lane_a["sources"][0].endswith("lane_layer_a.json")
    assert rep["error_split"]["object"]["components"]["quantization_runtime"]["value"] is None
    assert "no detector_parity_dd block" in rep["error_split"]["object"]["components"]["quantization_runtime"]["reason"]
    assert "not measured (file not found" in md and "lane_layer_a.json" in md
    assert "NaN" not in md and " nan" not in md.lower()
    assert any("lane_layer_a.json" in m["reason"] for m in rep["not_measured"])
    for p in rp.PARTS:
        assert rep["fidelity_validity"][p]["status"] == "not computable"
        assert rep["fidelity_validity"][p]["reason"]
    assert rep["params"]["bootstrap_seed"] == 17 and rep["params"]["bootstrap_n"] == 2000


def test_gate_fails_when_candidate_is_too_low(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path, f13_map=0.37))
    rows = {(r["dataset"], r["candidate"]): r for r in rep["gates"]["object"]["rows"]}
    assert rows[("A73", "F13")]["verdict"] == "FAIL"
    assert rep["gates"]["object"]["overall"] == {"F13": "FAIL"}


def test_descriptive_only_fidelity_blocks_the_gate(tmp_path):
    seg = ["a", "b", "c", "d"]
    fid = dict(zip(seg, [0.9, 0.8, 0.7, 0.6]))
    acc = dict(zip(seg, [0.1, 0.2, 0.3, 0.4]))          # rank-reversed: rho = -1
    rep, md = run_main(make_inputs(tmp_path, per_segment_fid=fid, per_segment_acc=acc))
    v = rep["fidelity_validity"]["object"]
    assert v["rho"] == pytest.approx(-1.0) and v["status"] == "descriptive only" and v["n_segments"] == 4
    row = [r for r in rep["gates"]["object"]["rows"] if r["candidate"] == "F13"][0]
    assert row["verdict"] == "not evaluable" and "descriptive only" in row["note"]


def test_valid_fidelity_keeps_the_gate(tmp_path):
    seg = ["a", "b", "c", "d"]
    fid = dict(zip(seg, [0.6, 0.7, 0.8, 0.9]))
    acc = dict(zip(seg, [0.1, 0.2, 0.3, 0.4]))
    rep, _ = run_main(make_inputs(tmp_path, per_segment_fid=fid, per_segment_acc=acc))
    v = rep["fidelity_validity"]["object"]
    assert v["rho"] == pytest.approx(1.0) and v["status"] == "valid"
    row = [r for r in rep["gates"]["object"]["rows"] if r["candidate"] == "F13"][0]
    assert row["verdict"] == "PASS"


def test_main_exit_2_without_protocol(tmp_path):
    args = make_inputs(tmp_path)
    args[args.index("--protocol") + 1] = str(tmp_path / "missing_protocol.json")
    assert rp.main(args) == 2


def test_chart_points_keep_missing_items_with_reason(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path))
    lane = {p["label"]: p for p in rep["chart_points"]["lane"]}
    assert lane["CULane val: student vs teacher"]["value"] is None
    assert "file not found" in lane["CULane val: student vs teacher"]["reason"]
    assert lane["A73 F0L: vs teacher"]["value"] == pytest.approx(0.84)
    obj = {p["label"]: p for p in rep["chart_points"]["object"]}
    assert obj["BDD val: phone vs teacher"]["kind"] == "fidelity" and obj["BDD val: phone vs GT"]["kind"] == "accuracy"
    assert obj["BDD val: phone vs GT"]["lo"] == pytest.approx(0.53) and obj["BDD val: phone vs GT"]["hi"] == pytest.approx(0.57)



# ---------------------------------------------------------------- object gate: candidates are detectors, not schedules

def test_select_detector_candidates_by_sha():
    same = {"F0L": "aaa", "F12L": "aaa", "F12S": "aaa", "F13": "aaa"}
    cands, why = rp.select_detector_candidates(same, "F0L")
    assert cands == []
    assert why == "not evaluable: no detector candidate on A73 yet (all runs use D-b)"
    cands, why = rp.select_detector_candidates({"F0L": "aaa", "F12L": "aaa", "F13": "bbb", "F9": "ccc"}, "F0L")
    assert cands == ["F13", "F9"] and why is None
    # an unknown sha256 is never a candidate and is named in the reason
    cands, why = rp.select_detector_candidates({"F0L": "aaa", "F12L": "aaa", "F13": None}, "F0L")
    assert cands == [] and "sha256 unknown for F13" in why and "no detector candidate on A73 yet" in why
    # an unknown default sha256: nothing can be compared
    cands, why = rp.select_detector_candidates({"F0L": None, "F13": "bbb"}, "F0L")
    assert cands == [] and "app default F0L is unknown" in why
    assert rp.select_detector_candidates({"F0L": "aaa"}, "F0L", "X1")[1].endswith("(all runs use X1)")


def test_object_gate_not_evaluable_when_every_run_uses_the_same_detector(tmp_path):
    rep, md = run_main(make_inputs(tmp_path, f13_sha="aaa"))
    g = rep["gates"]["object"]
    assert g["candidates"] == [] and g["overall"] == {}
    assert g["not_evaluable_reason"] == "not evaluable: no detector candidate on A73 yet (all runs use D-b)"
    a73 = [r for r in g["rows"] if r["dataset"] == "A73"]
    assert len(a73) == 1 and a73[0]["candidate"] == "none" and a73[0]["verdict"] == "not evaluable"
    assert "no detector candidate on A73 yet (all runs use D-b)" in a73[0]["note"]
    # the per-variant object fidelity stays in the report as a descriptive table and the report says what it shows
    assert rep["layer_b"]["variants"]["F13"]["object_map50"]["value"] == pytest.approx(0.39)
    assert rep["layer_b"]["detectors"]["F13"]["sha256"] == "aaa" == rep["layer_b"]["detectors"]["F0L"]["sha256"]
    assert "differ only in the detector schedule" in md
    assert "not evaluable: no detector candidate on A73 yet (all runs use D-b)" in md


def test_object_gate_uses_only_variants_with_a_different_detector(tmp_path):
    rep, md = run_main(make_inputs(tmp_path, f13_map=0.39, f13_sha="bbb"))
    g = rep["gates"]["object"]
    assert g["candidates"] == ["F13"] and g["not_evaluable_reason"] is None
    rows = {(r["dataset"], r["candidate"]): r for r in g["rows"]}
    assert rows[("A73", "F13")]["verdict"] == "PASS"
    assert ("A73", "none") not in rows
    assert "All variants use the same detector" not in md
    assert "Only a variant whose detector sha256 differs" in md


def test_object_candidate_with_unknown_detector_sha_is_not_gated(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path, f13_sha=None))
    g = rep["gates"]["object"]
    assert g["candidates"] == [] and "sha256 unknown for F13" in g["not_evaluable_reason"]
    assert rep["layer_b"]["detectors"]["F13"]["sha256"] is None
    assert "run.json" in rep["layer_b"]["detectors"]["F13"]["reason"]


def test_lane_gate_still_compares_every_other_variant(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path, f13_sha="aaa"))
    assert rep["gates"]["lane"]["rows"][0]["candidate"] == "F13"
    assert rep["gates"]["lane"]["rows"][0]["verdict"] == "PASS"


# ---------------------------------------------------------------- Spearman units (hand data)

def car(x, conf=0.9):
    return {"cls": "car", "conf": conf, "x1": x, "y1": 10.0, "x2": x + 40.0, "y2": 50.0}


def test_per_unit_abs_rel_by_hand():
    pairs = [(11.0, 10.0), (9.0, 10.0), (30.0, 20.0), (10.0, 10.0)]
    out = rp.per_unit_abs_rel(pairs, ["0000", "0000", "0001", "0002"])
    assert out == {"0000": pytest.approx(0.1), "0001": pytest.approx(0.5), "0002": pytest.approx(0.0)}
    assert rp.per_unit_abs_rel([], []) == {}
    with pytest.raises(ValueError):
        rp.per_unit_abs_rel([(1.0, 1.0)], [])


def test_object_chunk_values_by_hand():
    order = ["a", "b", "c", "d"]
    pred = {p: [car(10.0)] for p in order}
    pseudo = {p: [car(10.0)] for p in order}                                  # every prediction hits the pseudo-GT
    gt = {"a": [car(10.0)], "b": [car(300.0)], "c": [car(10.0)], "d": [car(10.0)]}   # b: the GT box is somewhere else
    fid, acc = rp.object_chunk_values(order, pred, pseudo, gt, size=2)
    assert fid == {"0000": pytest.approx(1.0), "0001": pytest.approx(1.0)}
    # chunk 0 vs GT: confs 0.9 (hit), 0.9 (miss), 2 GT boxes -> precision 1, 0.5 at recall 0.5 -> AP 0.5; chunk 1: 2 hits of 2 -> 1.0
    assert acc == {"0000": pytest.approx(0.5), "0001": pytest.approx(1.0)}
    f1, a1 = rp.object_chunk_values(order, pred, pseudo, gt, size=3)           # chunks of 3 and 1 image
    assert sorted(f1) == ["0000", "0001"] and sorted(a1) == ["0000", "0001"]
    with pytest.raises(ValueError):
        rp.object_chunk_values(order, pred, pseudo, gt, size=0)


def test_validity_from_maps_rho_n_and_verdict():
    ids = ["a", "b", "c", "d"]
    e = rp.validity_from_maps(dict(zip(ids, [1, 2, 3, 4])), dict(zip(ids, [10, 20, 30, 40])), "unit x", ["s.json"])
    assert e["rho"] == pytest.approx(1.0) and e["n_segments"] == 4 and e["unit"] == "unit x"
    assert e["status"] == "valid" and e["verdict"] == "valid (rho >= 0.5)" and e["reason"] is None
    e = rp.validity_from_maps(dict(zip(ids, [1, 2, 3, 4])), dict(zip(ids, [4, 3, 2, 1])), "unit x", [])
    assert e["rho"] == pytest.approx(-1.0) and e["status"] == "descriptive only"
    assert e["verdict"] == "descriptive only (rho < 0.5)" and "descriptive only" in e["reason"]
    e = rp.validity_from_maps({"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 3}, "unit x", [])
    assert e["status"] == "not computable" and e["n_segments"] == 2 and "need 3" in e["reason"]
    # a unit missing a value on either side is dropped
    e = rp.validity_from_maps({"a": 1, "b": None, "c": 3, "d": 4}, {"a": 1, "b": 2, "c": 3, "d": 5}, "u", [])
    assert e["n_segments"] == 3 and e["rho"] == pytest.approx(1.0)


def write_bdd_images(root, fid_hits, acc_hits):
    """phone_images / bdd_val_gt / teacher_pseudo_gt_c05 of 4 images; a hit = the GT box equals the phone box, a miss = it is far away."""
    names = ["p0", "p1", "p2", "p3"]

    def images(hits=None):
        out = []
        for n, i in zip(names, range(4)):
            box = car(10.0) if hits is None or hits[i] else car(300.0)
            out.append({"path": n + ".jpg", "w": 1280, "h": 720, "boxes": [box]})
        return {"images": out}

    d = root / "bdd_layer_a"
    write(d / "phone_images.json", images())
    write(d / "teacher_pseudo_gt_c05.json", images(fid_hits))
    write(d / "bdd_val_gt.json", images(acc_hits))


def test_object_spearman_is_computed_per_image_chunk_and_stays_valid(tmp_path):
    args = make_inputs(tmp_path)
    # fidelity per image 1, 1, 0, 0 and accuracy 1, 0, 0, 0: ranks give rho = 2 / sqrt(12) = 0.577 >= 0.5
    write_bdd_images(tmp_path / "eval", [1, 1, 0, 0], [1, 0, 0, 0])
    rep, md = run_main(args + ["--bdd-chunk", "1"])
    v = rep["fidelity_validity"]["object"]
    assert v["rho"] == pytest.approx(2 / 12 ** 0.5) and v["n_segments"] == 4 and v["status"] == "valid"
    assert v["unit"].startswith("1-image chunk of BDD val") and v["verdict"] == "valid (rho >= 0.5)"
    row = [r for r in rep["gates"]["object"]["rows"] if r["candidate"] == "F13"][0]
    assert row["verdict"] == "PASS"
    units = rep["fidelity_validity_units"]["object"]
    assert units["fidelity"] == {"0000": 1.0, "0001": 1.0, "0002": 0.0, "0003": 0.0}
    assert units["accuracy"] == {"0000": 1.0, "0001": 0.0, "0002": 0.0, "0003": 0.0}
    assert "| object | 1-image chunk of BDD val" in md and "0.577" in md and "valid (rho >= 0.5)" in md


def test_object_spearman_below_half_makes_the_object_gate_descriptive(tmp_path):
    args = make_inputs(tmp_path)
    write_bdd_images(tmp_path / "eval", [1, 1, 0, 0], [0, 0, 1, 0])          # rho = -2 / sqrt(12)
    rep, _ = run_main(args + ["--bdd-chunk", "1"])
    v = rep["fidelity_validity"]["object"]
    assert v["rho"] == pytest.approx(-2 / 12 ** 0.5) and v["status"] == "descriptive only"
    row = [r for r in rep["gates"]["object"]["rows"] if r["candidate"] == "F13"][0]
    assert row["verdict"] == "not evaluable" and "descriptive only" in row["note"]


def test_object_units_missing_image_files_say_which(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path))
    u = rep["fidelity_validity_units"]["object"]
    assert u["fidelity"] is None and "per-image file not found" in u["reason"] and "phone_images.json" in u["reason"]
    assert "per-image file not found" in rep["fidelity_validity"]["object"]["reason"]


def test_lane_spearman_says_why_it_is_not_computable(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path))
    v = rep["fidelity_validity"]["lane"]
    assert v["status"] == "not computable" and v["rho"] is None and v["n_segments"] == 0
    assert v["unit"] == "200-image chunk of CULane VAL"
    assert "lane_layer_a.json" in v["reason"] and "per-image student F1" in v["reason"]


def test_lane_spearman_reason_when_lane_layer_a_exists_but_has_set_level_numbers_only(tmp_path):
    args = make_inputs(tmp_path)
    write(tmp_path / "eval" / "lane_layer_a.json", {"n": 9675, "agree_rate": 0.9, "ci95": {"agree_rate": [0.89, 0.91]}})
    rep, _ = run_main(args)
    r = rep["fidelity_validity"]["lane"]["reason"]
    assert "holds set-level numbers only" in r and "no per-image student F1" in r


def test_range_spearman_reason_without_kitti_runs(tmp_path):
    rep, _ = run_main(make_inputs(tmp_path))
    v = rep["fidelity_validity"]["range"]
    assert v["status"] == "not computable" and v["unit"] == "KITTI Tracking sequence"
    assert "FileNotFoundError" in v["reason"]


def test_range_units_need_both_range_runs(tmp_path):
    replay = tmp_path / "replay.json"
    write(replay, {"runs": [{"dir": "R0_0000", "seq": "0000", "range": "app", "ttc": "app"},
                            {"dir": "R2_0000", "seq": "0000", "range": "fuc", "ttc": "app"}]})
    runs = tmp_path / "kitti_runs"
    (runs / "R2_0000").mkdir(parents=True)
    (runs / "R2_0000" / "tracks.csv").write_text("frame\n", encoding="utf-8")
    u = rp.gather_range_units(replay, runs, tmp_path / "dtt")
    assert u["fid"] is None and u["acc"] is None and u["unit"] == "KITTI Tracking sequence"
    assert "needs the range=app and range=fuc KITTI runs" in u["reason"] and "app: no tracks.csv found" in u["reason"]
    assert "fuc:" not in u["reason"]


def test_per_segment_fallback_still_works_when_units_are_absent(tmp_path):
    seg = ["a", "b", "c"]
    fid = dict(zip(seg, [0.9, 0.8, 0.7]))
    acc = dict(zip(seg, [0.3, 0.2, 0.1]))
    rep, _ = run_main(make_inputs(tmp_path, per_segment_fid=fid, per_segment_acc=acc))
    v = rep["fidelity_validity"]["object"]
    assert v["rho"] == pytest.approx(1.0) and v["unit"] == "segment (per_segment key)"
