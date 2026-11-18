"""Tests of object_rv2/a73_adapt/report.py on hand-made gate.json files (schema a73_adapt_gate_v1).
Synthetic data worked out by hand; no GPU, no images, no network, no files outside tmp_path (numpy-free; matplotlib test skipped if absent)."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("a73_report", ROOT / "object_rv2" / "a73_adapt" / "report.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

D_B = 0.35


def fam_block(runs, have, bdd, ap7, diff, ci, keep_pass, gain_pass):
    """A family block as written by a73_adapt.evaluate (hand-made numbers)."""
    n = len(have)
    return {"runs": runs, "have": have, "complete": n == len(runs),
            "bdd_per_run": {r: bdd[r] for r in have}, "ap7_per_run": {r: ap7[r] for r in have},
            "keep_bdd": {"value": sum(bdd[r] for r in have) / n, "threshold": 0.5673, "pass": keep_pass},
            "a73_gain": {"ap7_mean": sum(ap7[r] for r in have) / n, "d_b": D_B, "diff": diff, "threshold": 0.03, "ci95": ci, "pass": gain_pass,
                         "bootstrap": {"mean": diff, "ci95": ci, "ci_above_zero": ci[0] > 0, "n_frames": 10, "n_groups": 4, "draws": 2000,
                                       "seed": 17, "group_by": "session"}}}


def gate_partial(x2_stop=True):
    """X1 has D-d only (passes numerically, gate says pass=false: 1/3 seeds); X2 has X2_s17 only, below D-b + 0.03."""
    bdd = {"D-b": 0.58, "D-d": 0.60, "X2_s17": 0.59}
    ap7 = {"D-b": D_B, "D-d": 0.42, "X2_s17": 0.30}
    g = {"schema": "a73_adapt_gate_v1",
         "families": {"X1": fam_block(R.FAMILIES["X1"], ["D-d"], bdd, ap7, 0.07, [0.05, 0.09], False, False),
                      "X2": fam_block(R.FAMILIES["X2"], ["X2_s17"], bdd, ap7, -0.05, [-0.07, 0.04], False, False)},
         "X2_vs_X1": None, "X1_pass": False, "X2_pass": False, "winner": None, "pass": False, "ap7": ap7,
         "bdd_val_7class_mAP50_pt": bdd,
         "tflite_mAP50": {"D-b": {"D-b_x.tflite": 0.57}, "D-d": {"D-d_x.tflite": 0.59}, "X2_s17": {"X2_s17_x.tflite": 0.58}}}
    if x2_stop:
        g["x2_stop"] = {"rule": "r", "reason": "x", "continue": False}
    return g


def gate_complete(winner="X1"):
    """Three seeds in X1 and X2; X1 passes both gates, X2 passes keep_bdd only unless winner is X2."""
    bdd = {"D-b": 0.58, "D-d": 0.60, "X1_s29": 0.58, "X1_s43": 0.62, "X2_s17": 0.60, "X2_s29": 0.60, "X2_s43": 0.60}
    ap7 = {"D-b": D_B, "D-d": 0.40, "X1_s29": 0.44, "X1_s43": 0.42, "X2_s17": 0.30, "X2_s29": 0.32, "X2_s43": 0.31}
    x1 = fam_block(R.FAMILIES["X1"], R.FAMILIES["X1"], bdd, ap7, 0.07, [0.05, 0.09], True, True)
    x2 = fam_block(R.FAMILIES["X2"], R.FAMILIES["X2"], bdd, ap7, -0.04, [-0.06, 0.01], True, False)
    g = {"schema": "a73_adapt_gate_v1", "families": {"X1": x1, "X2": x2}, "X2_vs_X1": None, "winner": winner, "pass": winner is not None,
         "ap7": ap7, "bdd_val_7class_mAP50_pt": bdd,
         "tflite_mAP50": {r: {r + "_x.tflite": v - 0.01} for r, v in bdd.items()}}
    if winner is None:
        g["families"]["X1"] = fam_block(R.FAMILIES["X1"], R.FAMILIES["X1"], bdd, ap7, 0.01, [-0.01, 0.03], True, False)
    return g


def summary(gate, files=None, warnings=None):
    return R.build_summary(gate, files or {}, dict(R.PROTOCOL_GATES), R.PROTOCOL_LEAKAGE, "2026-11-17", {"gate": "g", "runs_dir": "r", "e5_dir": "e",
                                                                                                         "protocol": "p"}, warnings if warnings is not None else [])


# ---------------------------------------------------------------- pure helpers
def test_mean_std_is_sample_std_and_n1_has_no_std():
    ms = R.mean_std([0.5, 0.6, 0.7])
    assert ms["n"] == 3 and ms["mean"] == pytest.approx(0.6) and ms["std"] == pytest.approx(0.1)
    one = R.mean_std([0.5, None, float("nan")])
    assert one == {"n": 1, "mean": 0.5, "std": None}
    assert R.mean_std([]) == {"n": 0, "mean": None, "std": None}
    assert R.pm_text(ms) == "0.6000 ± 0.1000 (n=3)"
    assert R.pm_text(one) == "0.5000 (n=1, std n/a)"
    assert R.pm_text(R.mean_std([])) == "pending"


def test_number_formats_and_pending():
    assert R.f4(0.58003) == "0.5800" and R.f4(None) == "pending" and R.f4(True) == "pending" and R.f4("x") == "pending"
    assert R.s4(-0.043) == "-0.0430" and R.s4(0.5) == "+0.5000" and R.s4(None) == "pending"
    assert R.ci_text([-0.0658, 0.0361]) == "[-0.0658, +0.0361]" and R.ci_text(None) == "pending"


def test_parity_text():
    assert R.parity_text(None) == "pending" and R.parity_text(True) == "pass" and R.parity_text(False) == "fail"
    assert R.parity_text({"pass": True}) == "pass" and R.parity_text({"other": 1}) == "pending" and R.parity_text("pass (A,C,D)") == "pass (A,C,D)"


def test_first_tflite_reads_both_layouts():
    assert R.first_tflite({"a.tflite": 0.57}) == 0.57
    assert R.first_tflite({"a.tflite": {"mAP50": 0.56, "x": 1}}) == 0.56
    assert R.first_tflite(None) is None and R.first_tflite({}) is None


def test_verdict_wording():
    v = R.verdict
    assert v(True, True, 3, 3, False) == "PASS"
    assert v(False, True, 3, 3, False) == "FAIL"
    assert v(False, True, 1, 3, False) == "PENDING (1/3 seeds)"
    assert v(False, True, 0, 3, False) == "PENDING (no runs)"
    assert v(False, False, 1, 3, True) == "FAIL (stopped early; 1/3 seeds run)"
    assert v(False, True, 1, 3, True) == "not completed (stopped early; 1/3 seeds run)"


# ---------------------------------------------------------------- rows and families
def test_missing_runs_are_pending_not_errors():
    s = summary(gate_partial(x2_stop=False))
    rows = {r["run"]: r for r in s["runs"]}
    assert rows["X1_s29"]["status"] == "pending" and rows["X1_s29"]["fold_b_ap7"] is None and rows["X1_s29"]["bdd_val_mAP50_pt"] is None
    assert rows["X2_s29"]["status"] == "pending"
    assert rows["D-d"]["status"] == "done" and rows["D-d"]["bdd_val_mAP50_tflite"] == 0.59 and rows["D-d"]["seed"] == 17
    assert rows["D-b"]["family"] == "baseline" and rows["X1_s43"]["seed"] == 43
    assert s["pending_runs"] == ["X1_s29", "X1_s43", "X2_s29", "X2_s43"] and s["not_run_runs"] == []
    md = R.render_md(s)
    assert "| X1_s29 | X1 | 29 | pending | pending | pending | pending | pending |" in md


def test_x2_stop_rule_marks_seeds_not_run():
    s = summary(gate_partial())
    rows = {r["run"]: r for r in s["runs"]}
    assert rows["X2_s29"]["status"] == "not run (X2 stop rule)" and rows["X2_s43"]["status"] == "not run (X2 stop rule)"
    assert s["pending_runs"] == ["X1_s29", "X1_s43"] and s["not_run_runs"] == ["X2_s29", "X2_s43"]
    assert s["families"]["X2"]["stopped"] is True and s["families"]["X1"]["stopped"] is False


def test_partial_gate_values_and_verdicts():
    s = summary(gate_partial())
    x1, x2 = s["families"]["X1"], s["families"]["X2"]
    assert x1["bdd_pt"] == {"n": 1, "mean": 0.60, "std": None} and x1["ap7"]["mean"] == 0.42
    assert x1["keep_bdd"]["meets_threshold"] is True and x1["keep_bdd"]["gate_pass"] is False
    assert x1["keep_bdd"]["verdict"] == "PENDING (1/3 seeds)" and x1["a73_gain"]["verdict"] == "PENDING (1/3 seeds)"
    assert x1["a73_gain"]["meets_threshold"] is True and x1["a73_gain"]["ci95"] == [0.05, 0.09]
    assert x2["a73_gain"]["meets_threshold"] is False and x2["a73_gain"]["verdict"] == "FAIL (stopped early; 1/3 seeds run)"
    assert x2["keep_bdd"]["verdict"] == "not completed (stopped early; 1/3 seeds run)"
    assert s["gates"]["X2_vs_X1"]["verdict"] == "not evaluated (X2 stopped after 1/3 seeds)"
    assert s["gates"]["parity"]["verdict"].startswith("PENDING (no winner yet")
    assert s["gates"]["phone"]["verdict"].startswith("PENDING (no winner yet")
    assert any("sets pass=false" in n for n in s["notes"])


def test_complete_families_mean_std():
    s = summary(gate_complete("X1"))
    x1 = s["families"]["X1"]
    assert x1["complete"] and x1["n_done"] == 3
    assert x1["bdd_pt"]["mean"] == pytest.approx(0.60) and x1["bdd_pt"]["std"] == pytest.approx(0.02)
    assert x1["ap7"]["mean"] == pytest.approx(0.42) and x1["ap7"]["std"] == pytest.approx(0.02)
    assert x1["bdd_tflite"]["mean"] == pytest.approx(0.59)
    assert x1["keep_bdd"]["verdict"] == "PASS" and x1["a73_gain"]["verdict"] == "PASS"
    assert s["families"]["X2"]["a73_gain"]["verdict"] == "FAIL"           # complete, below threshold


# ---------------------------------------------------------------- winner
def test_winner_pending_while_x1_can_still_pass():
    s = summary(gate_partial())
    assert s["winner"]["value"] == "pending" and s["winner"]["decided"] is False
    assert "Finish the pending runs (X1_s29, X1_s43)" in s["next_step"] and "F15" in s["next_step"] and "speed only" in s["next_step"]
    assert "**Winner: none yet (undecided).**" in R.render_md(s)


def test_winner_x1_and_x2_come_from_gate_json():
    s = summary(gate_complete("X1"))
    assert s["winner"] == {"value": "X1", "decided": True, "state": "X1 3/3 seeds, complete; X2 3/3 seeds, complete"}
    assert s["next_step"].startswith("F15 phone runs (F13 with the X1 detector") and "speed only" in s["next_step"]
    assert "**Winner: X1.**" in R.render_md(s)
    assert s["gates"]["parity"]["verdict"] == "PENDING (device test not reported)"
    assert s["gates"]["phone"]["verdict"] == "PENDING (F15 not reported)"
    g = gate_complete("X2")
    assert summary(g)["winner"]["value"] == "X2"


def test_winner_none_when_every_family_is_complete_or_stopped():
    s = summary(gate_complete(None))
    assert s["winner"]["value"] == "none" and s["winner"]["decided"] is True
    assert s["next_step"].startswith("No detector passed") and "negative result" in s["next_step"]
    assert s["gates"]["parity"]["verdict"] == "not needed (no winner)"
    g = gate_partial()                                   # X2 stopped, X1 complete but failing -> none
    bdd, ap7 = g["bdd_val_7class_mAP50_pt"], g["ap7"]
    for r, b, a in (("X1_s29", 0.60, 0.36), ("X1_s43", 0.60, 0.36)):
        bdd[r], ap7[r] = b, a
    g["families"]["X1"] = fam_block(R.FAMILIES["X1"], R.FAMILIES["X1"], bdd, ap7, 0.01, [-0.01, 0.03], True, False)
    assert summary(g)["winner"]["value"] == "none"


def test_parity_pass_reported_per_run_gives_pass():
    g = gate_complete("X1")
    g["parity_per_run"] = {r: {"pass": True} for r in R.FAMILIES["X1"]}
    s = summary(g)
    assert s["gates"]["parity"]["verdict"] == "PASS"
    g["parity_per_run"]["X1_s43"] = {"pass": False}
    assert summary(g)["gates"]["parity"]["verdict"] == "FAIL"
    g["phone"] = {"pass": True}
    assert summary(g)["gates"]["phone"]["verdict"] == "PASS"


# ---------------------------------------------------------------- per-run files
def test_run_files_fill_in_a_run_missing_from_gate_and_warn(tmp_path):
    files = {"X1_s29": {"result": {"pt": {"mAP50": 0.59}, "tflite": {"x.tflite": {"mAP50": 0.58}}}, "foldb": {"ap7": 0.41}}}
    warnings = []
    s = summary(gate_partial(), files, warnings)
    row = next(r for r in s["runs"] if r["run"] == "X1_s29")
    assert row["status"] == "done" and row["in_gate_json"] is False
    assert (row["bdd_val_mAP50_pt"], row["bdd_val_mAP50_tflite"], row["fold_b_ap7"]) == (0.59, 0.58, 0.41)
    assert s["families"]["X1"]["n_done"] == 2 and s["families"]["X1"]["gate_json_in_sync"] is False
    assert any("re-run `a73_adapt.py gate`" in w for w in warnings)


def test_run_dirs_and_reader(tmp_path):
    d = R.run_dirs(tmp_path / "runs", tmp_path / "e5")
    assert d["D-b"] == tmp_path / "e5" / "D-b" and d["D-d"] == tmp_path / "e5" / "D-d"
    assert d["X1_s29"] == tmp_path / "runs" / "X1_s29" and d["X2_s17"] == tmp_path / "runs" / "X2_s17"
    (tmp_path / "runs" / "X1_s29").mkdir(parents=True)
    (tmp_path / "runs" / "X1_s29" / "result.json").write_text('{"pt": {"mAP50": 0.5}}', encoding="utf-8")
    (tmp_path / "runs" / "X1_s43").mkdir(parents=True)
    (tmp_path / "runs" / "X1_s43" / "result.json").write_text("{broken", encoding="utf-8")
    w = []
    files = R.read_run_files(d, w)
    assert files["X1_s29"]["result"] == {"pt": {"mAP50": 0.5}} and files["X1_s29"]["foldb"] is None
    assert files["X1_s43"]["result"] is None and len(w) == 1 and "unreadable" in w[0]
    assert files["X2_s17"] == {"result": None, "foldb": None}


# ---------------------------------------------------------------- protocol wording and markdown
def test_gate_wording_is_the_protocols_and_in_the_markdown():
    md = R.render_md(summary(gate_partial()))
    for k in R.GATE_ORDER:
        assert "- **%s**: %s" % (k, R.PROTOCOL_GATES[k]) in md
    assert R.PROTOCOL_GATES["keep_bdd"] == "mean over seeds of BDD val 7-class mAP50 >= 0.5673 (G1)"
    assert R.PROTOCOL_GATES["a73_gain"].endswith("the paired bootstrap 95% CI of the difference above 0")
    assert "| keep_bdd | X1 | 0.6000 (mean of 1/3 seeds) | >= 0.5673 | yes | PENDING (1/3 seeds) |" in md
    assert "| a73_gain | X2 | -0.0500, CI [-0.0700, +0.0400] | >= +0.0300 and CI above 0 | no | FAIL (stopped early; 1/3 seeds run) |" in md


def test_registered_protocol_file_matches_embedded_wording():
    proto = ROOT / "docs" / "reports" / "object" / "a73_adapt_v1.json"
    if not proto.is_file():
        pytest.skip("protocol file not in this checkout")
    w = []
    gates, leak, reg = R.load_protocol(proto, w)
    assert gates == R.PROTOCOL_GATES and leak == R.PROTOCOL_LEAKAGE and reg == "2026-11-17" and w == []


def test_protocol_file_overrides_embedded_wording(tmp_path):
    p = tmp_path / "proto.json"
    p.write_text(json.dumps({"registered_utc": "2030-01-01", "gates": {"keep_bdd": "NEW WORDING"}, "folds": {"leakage": "NEW LEAK"}}), encoding="utf-8")
    w = []
    gates, leak, reg = R.load_protocol(p, w)
    assert gates["keep_bdd"] == "NEW WORDING" and gates["a73_gain"] == R.PROTOCOL_GATES["a73_gain"] and leak == "NEW LEAK" and reg == "2030-01-01"
    gates, leak, reg = R.load_protocol(tmp_path / "missing.json", w)
    assert gates == R.PROTOCOL_GATES and leak == R.PROTOCOL_LEAKAGE and reg is None and len(w) == 1


def test_leakage_and_next_step_in_markdown():
    md = R.render_md(summary(gate_partial()))
    assert "## Leakage note" in md and "20261004_130656" in md and "speed only, not accuracy or fidelity" in md
    assert "## Next step" in md and "F15 phone runs" in md and "for speed only" in md
    assert "![fold B AP7 per run with CI and BDD val mAP50](a73_adapt_v1.png)" in md
    assert "| X1 | 1/3 | 0.4200 | 0.3500 | +0.0700 | [+0.0500, +0.0900] | 2000 | 4 | 10 |" in md
    assert "| X1 | 1/3 (D-d) | 0.6000 (n=1, std n/a) | 0.5900 (n=1, std n/a) | 0.4200 (n=1, std n/a) |" in md


def test_gate_must_have_families():
    with pytest.raises(SystemExit):
        R.check_gate(None)
    with pytest.raises(SystemExit):
        R.check_gate({"schema": "x"})
    assert R.check_gate(gate_partial())["schema"] == "a73_adapt_gate_v1"


def test_empty_families_do_not_fail():
    g = {"schema": "a73_adapt_gate_v1", "families": {}, "winner": None, "pass": False, "ap7": {"D-b": D_B},
         "bdd_val_7class_mAP50_pt": {"D-b": 0.58}}
    s = summary(g)
    assert s["families"]["X1"]["keep_bdd"] is None and s["families"]["X1"]["a73_gain"] is None
    md = R.render_md(s)
    assert "| keep_bdd | X1 | pending |" in md and "| X1 | 0/3 |" in md


# ---------------------------------------------------------------- end to end
def test_main_writes_md_json_and_prints_one_line(tmp_path, capsys):
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(gate_partial()), encoding="utf-8")
    out = tmp_path / "out"
    rc = R.main(["--gate", str(gate), "--runs-dir", str(tmp_path / "runs"), "--e5-dir", str(tmp_path / "e5"),
                 "--protocol", str(tmp_path / "none.json"), "--out-dir", str(out), "--no-png"])
    assert rc == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["winner"] == "pending" and line["runs_done"] == 3 and line["pending"] == ["X1_s29", "X1_s43"] and line["png"] is False
    doc = json.loads((out / "a73_adapt_v1_result.json").read_text(encoding="utf-8"))
    assert doc["schema"] == "a73_adapt_report_v1" and doc["params"]["gate"] == gate.as_posix()
    assert doc["gate_json"]["pass"] is False and len(doc["runs"]) == 7
    assert any("protocol file not read" in w for w in doc["warnings"])
    assert "# a73_adapt v1: result report" in (out / "a73_adapt_v1_result.md").read_text(encoding="utf-8")
    assert not (out / "a73_adapt_v1.png").exists()


def test_main_fails_on_missing_gate(tmp_path):
    with pytest.raises(SystemExit):
        R.main(["--gate", str(tmp_path / "nope.json"), "--out-dir", str(tmp_path / "out"), "--no-png"])


def test_summary_is_json_serialisable_and_input_not_mutated():
    g = gate_partial()
    before = copy.deepcopy(g)
    s = summary(g)
    json.dumps(s)
    assert g == before


def test_render_png_writes_a_file(tmp_path):
    pytest.importorskip("matplotlib")
    for g in (gate_partial(), gate_complete("X1"), {"schema": "a73_adapt_gate_v1", "families": {}, "ap7": {"D-b": D_B},
                                                    "bdd_val_7class_mAP50_pt": {"D-b": 0.58}}):
        p = tmp_path / "c.png"
        R.render_png(summary(g), p)
        assert p.is_file() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        p.unlink()



# ---------------------------------------------------------------- X1 complete, X2 stopped (state after X1_s29 / X1_s43 finished)
def gate_x1_done_x2_stopped():
    """X1 has 3/3 seeds and passes; X2 stopped after X2_s17 (below D-b + 0.03). gate.json winner X1."""
    bdd = {"D-b": 0.58, "D-d": 0.60, "X1_s29": 0.58, "X1_s43": 0.62, "X2_s17": 0.59}
    ap7 = {"D-b": D_B, "D-d": 0.40, "X1_s29": 0.44, "X1_s43": 0.42, "X2_s17": 0.30}
    x1 = fam_block(R.FAMILIES["X1"], R.FAMILIES["X1"], bdd, ap7, 0.07, [0.05, 0.09], True, True)
    x2 = fam_block(R.FAMILIES["X2"], ["X2_s17"], bdd, ap7, -0.05, [-0.07, 0.04], True, False)
    return {"schema": "a73_adapt_gate_v1", "families": {"X1": x1, "X2": x2}, "X2_vs_X1": None, "X1_pass": True, "X2_pass": False,
            "winner": "X1", "pass": True, "ap7": ap7, "bdd_val_7class_mAP50_pt": bdd,
            "tflite_mAP50": {r: {r + "_x.tflite": v - 0.01} for r, v in bdd.items()},
            "x2_stop": {"rule": "r", "reason": "x", "continue": False}}


def test_x1_done_x2_stopped_winner_and_gates():
    s = summary(gate_x1_done_x2_stopped())
    assert s["winner"] == {"value": "X1", "decided": True, "state": "X1 3/3 seeds, complete; X2 1/3 seeds, stopped"}
    assert s["pending_runs"] == [] and s["not_run_runs"] == ["X2_s29", "X2_s43"]
    x1, x2 = s["families"]["X1"], s["families"]["X2"]
    assert x1["bdd_pt"]["mean"] == pytest.approx(0.60) and x1["bdd_pt"]["std"] == pytest.approx(0.02) and x1["ap7"]["std"] == pytest.approx(0.02)
    assert x1["keep_bdd"]["verdict"] == "PASS" and x1["a73_gain"]["verdict"] == "PASS" and x1["gate_json_in_sync"] is True
    assert x2["a73_gain"]["verdict"] == "FAIL (stopped early; 1/3 seeds run)" and s["gates"]["X2_vs_X1"]["verdict"].startswith("not evaluated")
    assert s["gates"]["parity"]["verdict"] == "PENDING (device test not reported)"
    assert s["next_step"].startswith("F15 phone runs (F13 with the X1 detector")
    assert s["warnings"] == []
    assert not any("sets pass=false" in n and n.startswith("X1") for n in s["notes"])
    assert any("X2 rests on a single seed" in n for n in s["notes"])
    md = R.render_md(s)
    assert "**Winner: X1.** X1 3/3 seeds, complete; X2 1/3 seeds, stopped." in md
    assert "| X1 | 3/3 (D-d, X1_s29, X1_s43) | 0.6000 ± 0.0200 (n=3) | 0.5900 ± 0.0200 (n=3) | 0.4200 ± 0.0200 (n=3) |" in md
    assert "| X1 | 3/3 | 0.4200 | 0.3500 | +0.0700 | [+0.0500, +0.0900] | 2000 | 4 | 10 |" in md
    assert "| a73_gain | X1 | +0.0700, CI [+0.0500, +0.0900] | >= +0.0300 and CI above 0 | yes | PASS |" in md
    assert "gate.json overall: pass = true, winner = X1." in md


def test_x1_s29_cuda_restart_deviation_is_reported():
    s = summary(gate_x1_done_x2_stopped())
    row = {r["run"]: r for r in s["runs"]}
    assert row["X1_s29"]["deviation"] and row["X1_s43"]["deviation"] is None and row["D-d"]["deviation"] is None
    assert [d["run"] for d in s["deviations"]] == ["X1_s29"]
    t = s["deviations"][0]["text"]
    for part in ("CUDA error: unknown error", "2026-11-17T19:55Z", "last.pt", "2026-11-18T04:03Z", "*.failed_cuda_20261118"):
        assert part in t
    md = R.render_md(s)
    assert "## Deviations" in md and "- **X1_s29**: the first training attempt was stopped by a transient 'CUDA error: unknown error'" in md
    json.dumps(s)
