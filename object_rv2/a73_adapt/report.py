"""a73_adapt result report: one table per run, mean +- std over seeds, paired bootstrap CI vs D-b, gate verdicts, winner, chart.

Reads the gate file written by `a73_adapt.py gate` (schema a73_adapt_gate_v1) plus, when present, the per-run result.json / foldb.json
files, and the registered protocol (docs/reports/object/a73_adapt_v1.json, read-only, only to quote its gate wording). A run without
results is shown as "pending"; nothing here fails because a run is missing. Gate numbers (mean, CI, pass) are taken from gate.json as
computed there; this script does not recompute the bootstrap (that needs the per-frame matches and the scorer outside this repo).

Pure functions need the standard library only; matplotlib is imported inside render_png().

  python object_rv2/a73_adapt/report.py --gate D:/FA26AI71_d4/out/a73_adapt/gate.json --runs-dir D:/FA26AI71_d4/out/a73_adapt \
      --e5-dir D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101 --out-dir docs/reports/object

Writes <out-dir>/a73_adapt_v1_result.md, a73_adapt_v1_result.json and a73_adapt_v1.png, prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCHEMA = "a73_adapt_report_v1"
BASELINE = "D-b"
FAMILIES = {"X1": ["D-d", "X1_s29", "X1_s43"], "X2": ["X2_s17", "X2_s29", "X2_s43"]}
ALL_RUNS = [BASELINE] + FAMILIES["X1"] + FAMILIES["X2"]
SEEDS = {"D-b": 17, "D-d": 17, "X1_s29": 29, "X1_s43": 43, "X2_s17": 17, "X2_s29": 29, "X2_s43": 43}
PENDING = "pending"
STEM = "a73_adapt_v1"
DEFAULT_GATE = Path("D:/FA26AI71_d4/out/a73_adapt/gate.json")
DEFAULT_RUNS_DIR = Path("D:/FA26AI71_d4/out/a73_adapt")
DEFAULT_E5_DIR = Path("D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101")
DEFAULT_PROTOCOL = REPO / "docs/reports/object/a73_adapt_v1.json"
DEFAULT_OUT_DIR = REPO / "docs/reports/object"

# Gate wording of the registered protocol (docs/reports/object/a73_adapt_v1.json "gates" / "folds.leakage"), verbatim. Used when the
# protocol file cannot be read; when it can, its own strings replace these.
PROTOCOL_GATES = {
    "keep_bdd": "mean over seeds of BDD val 7-class mAP50 >= 0.5673 (G1)",
    "a73_gain": "fold B AP7 (mean over seeds) >= D-b + 0.03 and the paired bootstrap 95% CI of the difference above 0",
    "X2_vs_X1": "X2 is preferred only if fold B AP7 >= X1 + 0.02 with CI above 0, else X1 (simpler data)",
    "parity": "exported TFLite fp16 544x960: parity A/C/D as app_test_protocol_v1 (|dmAP50| <= 0.01, P/R within 0.02, box match >= 0.95)",
    "phone": "F15 = F13 with the winning detector: T10, L3, det_rate >= 5 on 3 runs (speed only, see leakage)",
}
PROTOCOL_LEAKAGE = ("fold A includes session 20261004_130656, the session of the FPS clip a73_130656_20min: phone runs of an "
                    "A73-trained detector on that clip measure speed only, not accuracy or fidelity")
GATE_ORDER = ["keep_bdd", "a73_gain", "X2_vs_X1", "parity", "phone"]

# Known deviations from an uninterrupted run (stated by the operator, reported verbatim; not derived from the files).
RUN_DEVIATIONS = {
    "X1_s29": ("the first training attempt was stopped by a transient 'CUDA error: unknown error' at 2026-11-17T19:55Z; the run was "
               "rerun from last.pt on 2026-11-18T04:03Z. The state files of the failed attempt are kept as *.failed_cuda_20261118. "
               "The reported numbers come from the rerun (train_meta.json 'train_wall_s_this_session' covers the rerun session only)."),
}


# ---------------------------------------------------------------- small helpers
def num(x) -> float | None:
    """Finite float or None (bool and strings are not numbers)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def f4(x) -> str:
    v = num(x)
    return PENDING if v is None else "%.4f" % v


def s4(x) -> str:
    v = num(x)
    return PENDING if v is None else "%+.4f" % v


def ci_text(ci) -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2 or num(ci[0]) is None or num(ci[1]) is None:
        return PENDING
    return "[%+.4f, %+.4f]" % (ci[0], ci[1])


def mean_std(vals: list) -> dict:
    """n, mean, sample std (ddof=1; None for n < 2) of the finite values."""
    v = [float(x) for x in vals if num(x) is not None]
    if not v:
        return {"n": 0, "mean": None, "std": None}
    return {"n": len(v), "mean": sum(v) / len(v), "std": statistics.stdev(v) if len(v) > 1 else None}


def pm_text(ms: dict) -> str:
    if not ms or ms["n"] == 0:
        return PENDING
    if ms["std"] is None:
        return "%.4f (n=1, std n/a)" % ms["mean"]
    return "%.4f ± %.4f (n=%d)" % (ms["mean"], ms["std"], ms["n"])


def load_json(path, warnings: list):
    """Parsed JSON, or None when the file is missing (normal: the run is pending) or unreadable (a warning is added)."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        warnings.append("%s is unreadable (%s); treated as missing" % (p.as_posix(), e))
        return None


def parity_text(v) -> str:
    if isinstance(v, dict):
        v = v.get("pass") if "pass" in v else None
    if isinstance(v, bool):
        return "pass" if v else "fail"
    if isinstance(v, str) and v.strip():
        return v.strip()
    return PENDING


def first_tflite(d) -> float | None:
    """mAP50 of the first TFLite entry: gate.json stores {name: value}, result.json stores {name: {mAP50: value, ...}}."""
    if not isinstance(d, dict):
        return None
    for v in d.values():
        x = num(v.get("mAP50")) if isinstance(v, dict) else num(v)
        if x is not None:
            return x
    return None


# ---------------------------------------------------------------- inputs
def load_protocol(path, warnings: list) -> tuple[dict, str, str | None]:
    """(gate wording, leakage note, registered date). Falls back to the embedded verbatim copy."""
    doc = load_json(path, warnings)
    gates, leak, reg = dict(PROTOCOL_GATES), PROTOCOL_LEAKAGE, None
    if not isinstance(doc, dict):
        warnings.append("protocol file not read: embedded copy of its gate wording used")
        return gates, leak, reg
    g = doc.get("gates")
    if isinstance(g, dict):
        for k in gates:
            if isinstance(g.get(k), str):
                gates[k] = g[k]
    lk = (doc.get("folds") or {}).get("leakage") if isinstance(doc.get("folds"), dict) else None
    if isinstance(lk, str):
        leak = lk
    if isinstance(doc.get("registered_utc"), str):
        reg = doc["registered_utc"]
    return gates, leak, reg


def run_dirs(runs_dir: Path, e5_dir: Path) -> dict:
    """Where each run's result.json / foldb.json lives: D-b and D-d are E5 runs, the rest are a73_adapt runs."""
    return {r: (Path(e5_dir) if r in (BASELINE, "D-d") else Path(runs_dir)) / r for r in ALL_RUNS}


def read_run_files(dirs: dict, warnings: list) -> dict:
    return {r: {"result": load_json(d / "result.json", warnings), "foldb": load_json(d / "foldb.json", warnings)} for r, d in dirs.items()}


def check_gate(gate) -> dict:
    if not isinstance(gate, dict) or not isinstance(gate.get("families"), dict):
        raise SystemExit("gate file is not an a73_adapt gate (no 'families' block); run `a73_adapt.py gate` first")
    return gate


def is_stopped(gate: dict, fam: str) -> bool:
    """X2 seeds 29/43 are not run when x2_stop.json says continue = false (registered rule, seed 17 alone decides)."""
    stop = gate.get("x2_stop")
    return fam == "X2" and isinstance(stop, dict) and stop.get("continue") is False


# ---------------------------------------------------------------- rows, families, gates
def build_rows(gate: dict, files: dict) -> list[dict]:
    """One row per run; gate.json values first, per-run files as fallback. Missing values stay None (printed as pending)."""
    bdd_g = gate.get("bdd_val_7class_mAP50_pt") or {}
    tfl_g = gate.get("tflite_mAP50") or {}
    ap_g = dict(gate.get("ap7") or {})
    for f in gate["families"].values():
        for r, v in ((f or {}).get("ap7_per_run") or {}).items():
            ap_g.setdefault(r, v)
    par_g = gate.get("parity_per_run") or {}
    fam_of = {BASELINE: "baseline", **{r: fam for fam, runs in FAMILIES.items() for r in runs}}
    rows = []
    for run in ALL_RUNS:
        res = (files.get(run) or {}).get("result") or {}
        fb = (files.get(run) or {}).get("foldb") or {}
        in_gate = num(bdd_g.get(run)) is not None and num(ap_g.get(run)) is not None
        bdd = num(bdd_g.get(run))
        if bdd is None:
            bdd = num((res.get("pt") or {}).get("mAP50"))
        tfl = first_tflite(tfl_g.get(run))
        if tfl is None:
            tfl = first_tflite(res.get("tflite"))
        ap7 = num(ap_g.get(run))
        if ap7 is None:
            ap7 = num(fb.get("ap7"))
        have = (bdd is not None) + (ap7 is not None)
        status = "done" if have == 2 else "partial" if have == 1 else "pending"
        if status == "pending" and fam_of[run] == "X2" and is_stopped(gate, "X2"):
            status = "not run (X2 stop rule)"
        rows.append({"run": run, "family": fam_of[run], "seed": SEEDS[run], "bdd_val_mAP50_pt": bdd, "bdd_val_mAP50_tflite": tfl,
                     "fold_b_ap7": ap7, "parity": parity_text(par_g.get(run, res.get("parity"))), "status": status,
                     "in_gate_json": bool(in_gate), "deviation": RUN_DEVIATIONS.get(run)})
    return rows


def verdict(passed, meets, n_have: int, n_total: int, stopped: bool) -> str:
    """PASS / FAIL / PENDING for one family gate. gate.json passes only complete families; a stopped family cannot complete."""
    if passed:
        return "PASS"
    if n_have >= n_total:
        return "FAIL"
    if n_have == 0:
        return "PENDING (no runs)"
    if stopped:
        return ("FAIL" if not meets else "not completed") + " (stopped early; %d/%d seeds run)" % (n_have, n_total)
    return "PENDING (%d/%d seeds)" % (n_have, n_total)


def summarize_family(fam: str, rows_by_run: dict, gate: dict) -> dict:
    runs = FAMILIES[fam]
    done = [rows_by_run[r] for r in runs if rows_by_run[r]["status"] == "done"]
    gf = gate["families"].get(fam) or {}
    n_gate = len(gf.get("have") or [])
    stopped = is_stopped(gate, fam)
    out = {"runs": runs, "seeds_done": [r["run"] for r in done], "n_done": len(done), "n_total": len(runs),
           "complete": len(done) == len(runs), "stopped": stopped,
           "bdd_pt": mean_std([r["bdd_val_mAP50_pt"] for r in done]),
           "bdd_tflite": mean_std([r["bdd_val_mAP50_tflite"] for r in done]),
           "ap7": mean_std([r["fold_b_ap7"] for r in done]), "keep_bdd": None, "a73_gain": None,
           "gate_json_runs": list(gf.get("have") or []), "gate_json_in_sync": sorted(gf.get("have") or []) == sorted(r["run"] for r in done)}
    kb, ag = gf.get("keep_bdd"), gf.get("a73_gain")
    if isinstance(kb, dict) and num(kb.get("value")) is not None and num(kb.get("threshold")) is not None:
        meets = kb["value"] >= kb["threshold"]
        out["keep_bdd"] = {"value": kb["value"], "threshold": kb["threshold"], "meets_threshold": bool(meets), "gate_pass": bool(kb.get("pass")),
                           "verdict": verdict(kb.get("pass"), meets, n_gate, len(runs), stopped)}
    if isinstance(ag, dict) and num(ag.get("diff")) is not None and isinstance(ag.get("ci95"), list) and len(ag["ci95"]) == 2:
        boot = ag.get("bootstrap") or {}
        meets = bool(ag["diff"] >= ag["threshold"] and ag["ci95"][0] > 0)
        out["a73_gain"] = {"ap7_mean": ag.get("ap7_mean"), "d_b": ag.get("d_b"), "diff": ag["diff"], "ci95": ag["ci95"],
                           "threshold": ag["threshold"], "ci_above_zero": bool(ag["ci95"][0] > 0), "meets_threshold": meets,
                           "gate_pass": bool(ag.get("pass")), "n_frames": boot.get("n_frames"), "n_groups": boot.get("n_groups"),
                           "draws": boot.get("draws"), "seed": boot.get("seed"), "group_by": boot.get("group_by"),
                           "verdict": verdict(ag.get("pass"), meets, n_gate, len(runs), stopped)}
    return out


def x2_vs_x1(gate: dict, fams: dict) -> dict:
    g = gate.get("X2_vs_X1")
    if isinstance(g, dict):
        return {"diff": g.get("diff"), "ci95": g.get("ci95"), "threshold": g.get("threshold"), "gate_pass": bool(g.get("pass")),
                "verdict": "PASS" if g.get("pass") else "FAIL"}
    x2 = fams["X2"]
    text = ("not evaluated (X2 stopped after %d/%d seeds)" % (x2["n_done"], x2["n_total"]) if x2["stopped"]
            else "PENDING (needs 3 seeds of X1 and of X2)")
    return {"diff": None, "ci95": None, "threshold": 0.02, "gate_pass": False, "verdict": text}


def family_state(f: dict) -> str:
    if f["complete"]:
        return "complete"
    return "stopped" if f["stopped"] else "pending"


def decide_winner(gate: dict, fams: dict) -> dict:
    """X1, X2, none (every family complete or stopped and nothing passed) or pending (a family can still pass)."""
    w = gate.get("winner")
    states = "; ".join("%s %d/%d seeds, %s" % (fam, f["n_done"], f["n_total"], family_state(f)) for fam, f in fams.items())
    if w in FAMILIES:
        return {"value": w, "decided": True, "state": states}
    if all(family_state(f) != "pending" for f in fams.values()):
        return {"value": "none", "decided": True, "state": states}
    return {"value": PENDING, "decided": False, "state": states}


def external_verdict(gate: dict, key: str, winner: dict, rows_by_run: dict) -> str:
    """parity and phone are measured outside gate.json: pending until a winner exists and reports them."""
    if not winner["decided"] or winner["value"] == "none":
        return "PENDING (no winner yet; measured on the winning detector, not in gate.json)" if not winner["decided"] else "not needed (no winner)"
    if key == "parity":
        vals = [rows_by_run[r]["parity"] for r in FAMILIES[winner["value"]] if rows_by_run[r]["status"] == "done"]
        if vals and all(v == "pass" for v in vals):
            return "PASS"
        if any(v == "fail" for v in vals):
            return "FAIL"
        return "PENDING (device test not reported)"
    ph = gate.get("phone")
    if isinstance(ph, dict) and isinstance(ph.get("pass"), bool):
        return "PASS" if ph["pass"] else "FAIL"
    return "PENDING (F15 not reported)"


def next_step(winner: dict, rows: list[dict], fams: dict) -> str:
    pend = [r["run"] for r in rows if r["status"] == "pending"]
    if winner["value"] in FAMILIES:
        return ("F15 phone runs (F13 with the %s detector: T10, L3, det_rate >= 5 on 3 runs), for speed only. Session 20261004_130656 is in "
                "fold A, so those runs say nothing about accuracy; accuracy claims stay with fold B AP7." % winner["value"])
    if winner["value"] == "none":
        return ("No detector passed the registered gates; report the negative result and keep D-b. F15 phone runs would measure speed only "
                "and do not change this verdict.")
    todo = "Finish the pending runs (%s)" % ", ".join(pend) if pend else "Re-run the gate"
    return ("%s, run `a73_adapt.py gate`, then regenerate this report. Only after a winner exists run the F15 phone runs (F13 with the "
            "winning detector), for speed only because session 20261004_130656 is in fold A." % todo)


def build_summary(gate: dict, files: dict, protocol_gates: dict, leakage: str, registered, params: dict, warnings: list) -> dict:
    rows = build_rows(gate, files)
    by_run = {r["run"]: r for r in rows}
    fams = {fam: summarize_family(fam, by_run, gate) for fam in FAMILIES}
    xv = x2_vs_x1(gate, fams)
    winner = decide_winner(gate, fams)
    notes = []
    for fam, f in fams.items():
        if not f["gate_json_in_sync"]:
            warnings.append("%s: runs with results %s differ from gate.json 'have' %s; re-run `a73_adapt.py gate`" %
                            (fam, f["seeds_done"], f["gate_json_runs"]))
        for g in ("keep_bdd", "a73_gain"):
            gg = f[g]
            if gg and gg["meets_threshold"] and not gg["gate_pass"] and not f["complete"]:
                tail = "the family was stopped early, so this gate is not completed" if f["stopped"] else "the verdict stays pending"
                notes.append("%s %s meets its threshold on the %d seed(s) so far, but gate.json sets pass=false because the registered gate is "
                             "on the mean over %d seeds; %s." % (fam, g, f["n_done"], f["n_total"], tail))
    one_seed = [fam for fam, f in fams.items() if f["n_done"] == 1]
    notes.append("The bootstrap CI resamples the %s fold B session groups only; it does not include training-seed variance.%s" %
                 ((fams["X1"]["a73_gain"] or fams["X2"]["a73_gain"] or {}).get("n_groups") or 12,
                  (" %s rests on a single seed, which is weak evidence (protocol: \"1 seed = weak\")." % " and ".join(one_seed)) if one_seed else ""))
    deviations = [{"run": r["run"], "text": r["deviation"]} for r in rows if r["deviation"]]
    for d in deviations:
        notes.append("%s deviation: %s" % (d["run"], d["text"]))
    gates = {}
    for fam in FAMILIES:
        gates.setdefault("keep_bdd", {})[fam] = fams[fam]["keep_bdd"]
        gates.setdefault("a73_gain", {})[fam] = fams[fam]["a73_gain"]
    gates["X2_vs_X1"] = xv
    gates["parity"] = {"verdict": external_verdict(gate, "parity", winner, by_run)}
    gates["phone"] = {"verdict": external_verdict(gate, "phone", winner, by_run)}
    return {"schema": SCHEMA, "params": params, "protocol": {"schema": "a73_adapt_v1", "registered_utc": registered, "gate_wording": protocol_gates},
            "gate_json": {"schema": gate.get("schema"), "pass": bool(gate.get("pass")), "winner": gate.get("winner")},
            "runs": rows, "deviations": deviations, "families": fams, "gates": gates, "winner": winner, "leakage": leakage,
            "next_step": next_step(winner, rows, fams), "pending_runs": [r["run"] for r in rows if r["status"] in ("pending", "partial")],
            "not_run_runs": [r["run"] for r in rows if r["status"].startswith("not run")], "notes": notes, "warnings": warnings}


# ---------------------------------------------------------------- markdown
def render_md(s: dict) -> str:
    p, fams, gates, rows = s["params"], s["families"], s["gates"], s["runs"]
    w = s["winner"]
    L = ["# a73_adapt v1: result report", "",
         "Source: `%s` (schema `%s`), per-run files in `%s` and `%s`. Protocol: `%s` (registered %s). Generated by "
         "`object_rv2/a73_adapt/report.py`." % (p["gate"], s["gate_json"]["schema"], p["runs_dir"], p["e5_dir"], p["protocol"],
                                                s["protocol"]["registered_utc"] or "unknown"), ""]
    wtxt = {"pending": "none yet (undecided)", "none": "none"}.get(w["value"], w["value"])
    L += ["**Winner: %s.** %s." % (wtxt, w["state"]),
          "Runs with results: %d of %d. Pending: %s. Not run (X2 stop rule): %s." % (
              sum(r["status"] == "done" for r in rows), len(rows), ", ".join(s["pending_runs"]) or "none",
              ", ".join(s["not_run_runs"]) or "none"), "",
          "## Per-run results", "",
          "| Run | Family | Seed | BDD val mAP50 (pt) | BDD val mAP50 (TFLite fp16 544x960) | Fold B AP7 | Parity A/C/D | Status |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s |" % (r["run"], r["family"], r["seed"], f4(r["bdd_val_mAP50_pt"]),
                                                                f4(r["bdd_val_mAP50_tflite"]), f4(r["fold_b_ap7"]), r["parity"], r["status"]))
    L += ["", "Fold B AP7 = AP50 pooled over the 7 classes on the 299 held-out A73 frames (GT4w2, conf >= 0.25, IoU 0.5). BDD mAP50 = BDD val "
          "10k, 7 classes. Parity A/C/D is a device test and is not in gate.json.", ""]
    if s["deviations"]:
        L += ["## Deviations", ""] + ["- **%s**: %s" % (d["run"], d["text"]) for d in s["deviations"]] + [""]
    L += ["## Mean ± std over seeds", "", "Sample std (ddof=1); n/a with a single seed.", "",
          "| Series | Runs in | BDD mAP50 (pt) | BDD mAP50 (TFLite) | Fold B AP7 |", "|---|---|---|---|---|"]
    b = next(r for r in rows if r["run"] == BASELINE)
    bm = lambda v: pm_text(mean_std([v]))  # noqa: E731
    L.append("| D-b | %s | %s | %s | %s |" % ("D-b" if b["status"] == "done" else PENDING, bm(b["bdd_val_mAP50_pt"]),
                                              bm(b["bdd_val_mAP50_tflite"]), bm(b["fold_b_ap7"])))
    for fam, f in fams.items():
        L.append("| %s | %d/%d (%s) | %s | %s | %s |" % (fam, f["n_done"], f["n_total"], ", ".join(f["seeds_done"]) or "none", pm_text(f["bdd_pt"]),
                                                       pm_text(f["bdd_tflite"]), pm_text(f["ap7"])))
    L += ["", "## Paired bootstrap vs D-b", "",
          "Difference = family mean fold B AP7 minus D-b, resampling fold B session groups with the same draws for every series.", "",
          "| Series | Seeds in | Fold B AP7 mean | D-b | Difference | 95% CI | Draws | Session groups | Frames |", "|---|---|---|---|---|---|---|---|---|"]
    for fam, f in fams.items():
        g = f["a73_gain"]
        if g:
            # the CI comes from gate.json, so count the seeds gate.json used (it can lag behind the per-run files)
            L.append("| %s | %d/%d | %s | %s | %s | %s | %s | %s | %s |" % (fam, len(f["gate_json_runs"]), f["n_total"], f4(g["ap7_mean"]), f4(g["d_b"]),
                                                                          s4(g["diff"]), ci_text(g["ci95"]), g["draws"], g["n_groups"], g["n_frames"]))
        else:
            L.append("| %s | %d/%d | %s | %s | %s | %s | %s | %s | %s |" % (fam, f["n_done"], f["n_total"], *([PENDING] * 7)))
    xv = gates["X2_vs_X1"]
    L += ["", "X2 vs X1: %s." % (("difference %s, 95%% CI %s" % (s4(xv["diff"]), ci_text(xv["ci95"]))) if xv["diff"] is not None else xv["verdict"]), "",
          "## Gate verdicts", "", "Protocol wording (`%s`):" % s["params"]["protocol"], ""]
    gw = s["protocol"]["gate_wording"]
    L += ["- **%s**: %s" % (k, gw[k]) for k in GATE_ORDER]
    L += ["", "gate.json overall: pass = %s, winner = %s." % (str(s["gate_json"]["pass"]).lower(), s["gate_json"]["winner"]), "",
          "| Gate | Series | Measured | Threshold | Met on seeds so far | Verdict |", "|---|---|---|---|---|---|"]
    yn = lambda v: "yes" if v else "no"  # noqa: E731
    for fam in fams:
        g = gates["keep_bdd"][fam]
        L.append("| keep_bdd | %s | %s | >= %s | %s | %s |" % ((fam, "%s (mean of %d/%d seeds)" % (f4(g["value"]), fams[fam]["n_done"], fams[fam]["n_total"]),
                                                              f4(g["threshold"]), yn(g["meets_threshold"]), g["verdict"]) if g else
                                                             (fam, PENDING, PENDING, PENDING, PENDING)))
    for fam in fams:
        g = gates["a73_gain"][fam]
        L.append("| a73_gain | %s | %s | >= %s and CI above 0 | %s | %s |" % ((fam, "%s, CI %s" % (s4(g["diff"]), ci_text(g["ci95"])), s4(g["threshold"]),
                                                                              yn(g["meets_threshold"]), g["verdict"]) if g else
                                                                             (fam, PENDING, PENDING, PENDING, PENDING)))
    L.append("| X2_vs_X1 | X2 vs X1 | %s | >= %s and CI above 0 | n/a | %s |" % (
        "%s, CI %s" % (s4(xv["diff"]), ci_text(xv["ci95"])) if xv["diff"] is not None else "n/a", s4(xv["threshold"]), xv["verdict"]))
    L.append("| parity | winner | %s | see wording | n/a | %s |" % (PENDING, gates["parity"]["verdict"]))
    L.append("| phone | winner | %s | see wording | n/a | %s |" % (PENDING, gates["phone"]["verdict"]))
    L += ["", "## Winner", "", "**%s.** %s." % (wtxt[0].upper() + wtxt[1:], w["state"])]
    if w["value"] == PENDING:
        L.append("X1 and X2 are only declared once their gates can be decided on 3 seeds (X2 stops after seed 17 when the registered rule says so).")
    L += ["", "## Leakage note", "", "Protocol: %s." % s["leakage"],
          "So phone runs on that clip (F15) give speed only. Fold B AP7 is not affected: fold A (training) and fold B (held-out) share no "
          "session (D-d/overlap_check.json: no_overlap).", "",
          "## Next step", "", s["next_step"], "",
          "## Chart", "", "![fold B AP7 per run with CI and BDD val mAP50](%s.png)" % STEM, "",
          "Bars: fold B AP7 per run. Error bar on a family: paired bootstrap 95% CI of (family mean − D-b), placed around the family mean. "
          "Squares (right axis): BDD val 7-class mAP50 (pt); dashed line: G1 = 0.5673.", "", "## Notes", ""]
    L += ["- %s" % n for n in s["notes"]]
    L += ["- WARNING: %s" % x for x in s["warnings"]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- chart
def render_png(s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = s["runs"]
    colors = {"baseline": "#7f7f7f", "X1": "#1f77b4", "X2": "#d95f02"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax2 = ax.twinx()
    top = 0.0
    d_b = next(r["fold_b_ap7"] for r in rows if r["run"] == BASELINE)
    for i, r in enumerate(rows):
        v = r["fold_b_ap7"]
        if v is None:
            ax.text(i, 0.01, "pending", rotation=90, ha="center", va="bottom", color="#888888")
            continue
        ax.bar(i, v, width=0.55, color=colors[r["family"]], alpha=0.85)
        ax.text(i, v / 2, "%.3f" % v, ha="center", va="center", color="white", fontsize=8)
        top = max(top, v)
    for fam, f in s["families"].items():
        g = f["a73_gain"]
        if not g:
            continue
        xs = [i for i, r in enumerate(rows) if r["run"] in f["seeds_done"]]
        if xs:
            lo, hi = g["ci95"]
            ax.errorbar(sum(xs) / len(xs), g["ap7_mean"], yerr=[[g["diff"] - lo], [hi - g["diff"]]], fmt="D", color="black", capsize=5,
                        label="%s mean, 95%% CI of gain vs D-b" % fam)
            top = max(top, g["ap7_mean"] + hi - g["diff"])
    if d_b is not None:
        ax.axhline(d_b, color="#7f7f7f", linestyle="--", linewidth=1, label="D-b")
        ax.axhline(d_b + 0.03, color="#7f7f7f", linestyle=":", linewidth=1, label="D-b + 0.03")
        top = max(top, d_b + 0.03)
    ax.set_ylim(0, max(0.5, top + 0.05))
    ax.set_ylabel("fold B AP7 (AP50, 7 classes)")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["run"] for r in rows], rotation=20)
    bdd = [r["bdd_val_mAP50_pt"] for r in rows]
    g1 = next((f["keep_bdd"]["threshold"] for f in s["families"].values() if f["keep_bdd"]), 0.5673)
    for i, v in enumerate(bdd):
        if v is not None:
            ax2.plot(i, v, "s", color="black", markersize=6, label="BDD val mAP50 (pt)" if i == next(k for k, x in enumerate(bdd) if x is not None) else None)
    ax2.axhline(g1, color="#2ca02c", linestyle="--", linewidth=1, label="G1 = %.4f" % g1)
    vals = [v for v in bdd if v is not None] + [g1]
    ax2.set_ylim(min(vals) - 0.01, max(vals) + 0.01)
    ax2.set_ylabel("BDD val 7-class mAP50")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7, ncol=2)
    ax.set_title("a73_adapt v1: fold B AP7 per run (CI vs D-b) and BDD val mAP50")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def posix(p) -> str:
    return Path(p).as_posix()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", type=Path, default=DEFAULT_GATE, help="gate.json written by a73_adapt.py gate")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="folder with X1_*/X2_* run folders")
    ap.add_argument("--e5-dir", type=Path, default=DEFAULT_E5_DIR, help="folder with the E5 runs D-b and D-d")
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL, help="registered protocol json (read only, for the gate wording)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--no-png", action="store_true", help="skip the chart")
    args = ap.parse_args(argv)

    warnings: list[str] = []
    gate = check_gate(load_json(args.gate, warnings))
    files = read_run_files(run_dirs(args.runs_dir, args.e5_dir), warnings)
    wording, leakage, registered = load_protocol(args.protocol, warnings)
    out_md, out_json, out_png = (args.out_dir / n for n in (STEM + "_result.md", STEM + "_result.json", STEM + ".png"))
    params = {"gate": posix(args.gate), "runs_dir": posix(args.runs_dir), "e5_dir": posix(args.e5_dir), "protocol": posix(args.protocol),
              "out_md": posix(out_md), "out_json": posix(out_json), "out_png": posix(out_png), "std": "sample (ddof=1), n/a for one run",
              "ci_source": "gate.json (paired session bootstrap, not recomputed here)"}
    s = build_summary(gate, files, wording, leakage, registered, params, warnings)
    png_written = False
    if not args.no_png:
        try:
            render_png(s, out_png)
            png_written = True
        except ImportError as e:
            s["warnings"].append("chart not written: %s" % e)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_md(s), encoding="utf-8", newline="\n")
    print(json.dumps({"winner": s["winner"]["value"], "runs_done": sum(r["status"] == "done" for r in s["runs"]), "pending": s["pending_runs"],
                      "not_run": s["not_run_runs"],
                      "png": png_written, "out": [posix(out_md), posix(out_json)]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
