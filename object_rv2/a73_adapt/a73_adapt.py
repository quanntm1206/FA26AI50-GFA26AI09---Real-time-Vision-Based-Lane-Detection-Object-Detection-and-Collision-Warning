"""a73_adapt runner: does A73 data (human labels of fold A, then D1 pseudo-labels of other A73 sessions) make the phone detector better
on held-out A73 without forgetting BDD? Protocol (registered, do not edit): docs/reports/object/a73_adapt_v1.json.

Reuses object_rv2/e5/e5.py from E:/wt_e5 (RECIPE, val_pt, tflite export, val_tflite) by import: this module only points e5 at the
a73_adapt output directory, registers the X runs and swaps its data.yaml logic. RECIPE, classes (7), init yolo11n.pt are unchanged;
only the data list and the seed differ. Outputs go to D:/FA26AI71_d4/out/a73_adapt/<run>/ (never inside a repo).

  WSL train venv   ~/adas_object_work/.venv/bin/python a73_adapt.py train|val|foldb --run X1_s29
  WSL export venv  ~/e5_export_venv/bin/python        a73_adapt.py tflite|val_tflite --run X1_s29
  gate             ~/adas_object_work/.venv/bin/python a73_adapt.py gate       (last stdout line = one JSON line for autopilot)
  X2 seed rule     ~/adas_object_work/.venv/bin/python a73_adapt.py x2_check   (exit 0 = run seeds 29/43, exit 3 = stop, x2_stop.json)

Runs: X1_s29, X1_s43 = D-d data (BDD RFS + 298 fold A human frames x10); X2_s17/s29/s43 = D-d data + D1 pseudo-label frames.
Existing results used by the gate: D-b and D-d (seed 17) of E5 (E5_m1quan-5060ti_20261101) and their fold B scores in
D:/FA26AI71_d4/eval_e5dd_gt4w2_B/scores.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import foldb_eval as FB  # noqa: E402
import pseudo_labels as PL  # noqa: E402

POSIX = os.name == "posix"
D_ROOT = Path("/mnt/d/FA26AI71_d4" if POSIX else "D:/FA26AI71_d4")
OUT = D_ROOT / "out/a73_adapt"
E5_ROOT = Path(os.environ.get("A73_E5_ROOT", str(D_ROOT / "out/E5_m1quan-5060ti_20261101")))
E5_DIRS = [Path("/mnt/e/wt_e5/object_rv2/e5"), Path("E:/wt_e5/object_rv2/e5")]
EXISTING_SCORES = D_ROOT / "eval_e5dd_gt4w2_B/scores"
G1 = 0.5673                    # keep_bdd threshold (protocol gates.keep_bdd)
GAIN_VS_DB = 0.03              # a73_gain
X2_GAIN_VS_X1 = 0.02           # X2_vs_X1
DRAWS, SEED = FB.BOOT_DRAWS, FB.BOOT_SEED
REGISTERED_AP7 = {"D-b": 0.3479, "D-d": 0.4217}   # phone_fps_v1.json e5dd_foldB, used only as a scorer sanity check
BOOT_METRIC = "fold_B_AP7_gain_over_D-b_mean_over_seeds"

# run table: seed and data per run; family X1 includes the existing D-d (seed 17)
RUNS = {
    "X1_s29": {"family": "X1", "seed": 29, "data": "dd"},
    "X1_s43": {"family": "X1", "seed": 43, "data": "dd"},
    "X2_s17": {"family": "X2", "seed": 17, "data": "dd+pseudo"},
    "X2_s29": {"family": "X2", "seed": 29, "data": "dd+pseudo"},
    "X2_s43": {"family": "X2", "seed": 43, "data": "dd+pseudo"},
}
FAMILIES = {"X1": ["D-d", "X1_s29", "X1_s43"], "X2": ["X2_s17", "X2_s29", "X2_s43"]}


def run_table() -> dict[str, dict]:
    """run -> {family, seed, data, model} exactly as registered (the recipe itself is e5.RECIPE)."""
    return {r: {**v, "model": "yolo11n.pt"} for r, v in RUNS.items()}


def run_dir(run: str) -> Path:
    if run not in RUNS:
        raise SystemExit("unknown run %r, choose one of %s" % (run, ", ".join(RUNS)))
    return OUT / run


# ---------------------------------------------------------------- data lists
def compose_x2_lines(dd_lines: list[str], pseudo_lines: list[str]) -> list[str]:
    """D-d training list followed by the pseudo-label frames (x1). Refuses duplicates and empty inputs."""
    dd = [x for x in dd_lines if x.strip()]
    ps = [x for x in pseudo_lines if x.strip()]
    if not dd or not ps:
        raise SystemExit("empty D-d list or pseudo-label list")
    if len(set(ps)) != len(ps):
        raise SystemExit("duplicate pseudo-label frames")
    both = set(dd) & set(ps)
    if both:
        raise SystemExit("%d pseudo-label frames are already in the D-d list" % len(both))
    return dd + ps


def data_yaml_text(train_list: Path, val_dir: str) -> str:
    names = "\n".join("  %d: %s" % (i, n) for i, n in enumerate(PL.BDD_10))
    return "train: %s\nval: %s\nnc: 10\nnames:\n%s\n" % (Path(train_list).as_posix(), val_dir, names)


def data_yaml(run: str) -> Path:
    """X1 = the D-d data.yaml as it is. X2 = D-d list + pseudo list, written once to OUT/X2_train_list.txt."""
    dd_yaml = E5_ROOT / "D-d/data.yaml"
    if RUNS[run]["data"] == "dd":
        return dd_yaml
    rd = run_dir(run)
    p = rd / "data.yaml"
    if p.exists():
        return p
    if not (OUT / "pseudo/pseudo.done").exists():
        raise SystemExit("pseudo labels not done: run pseudo_labels.py first")
    lst = OUT / "X2_train_list.txt"
    if not lst.exists():
        lines = compose_x2_lines((E5_ROOT / "D-d/train_list.txt").read_text(encoding="utf-8").splitlines(),
                                 (OUT / "pseudo/pseudo_list.txt").read_text(encoding="utf-8").splitlines())
        lst.write_text("".join(x + "\n" for x in lines), encoding="utf-8", newline="\n")
    val = next(x.split(":", 1)[1].strip() for x in dd_yaml.read_text(encoding="utf-8").splitlines() if x.startswith("val:"))
    rd.mkdir(parents=True, exist_ok=True)
    p.write_text(data_yaml_text(lst, val), encoding="utf-8", newline="\n")
    return p


# ---------------------------------------------------------------- e5 hook
_E5 = None


def e5_module():
    """Import e5.py from wt_e5 and point it at OUT: its out_root/locked/data_yaml are module-level lookups, so replacing them
    reuses train, val, tflite and val_tflite unchanged. plan_locked.json (classes, workers, G1 threshold) stays the E5 one."""
    global _E5
    if _E5 is not None:
        return _E5
    src = FB.first_existing([p for p in E5_DIRS if (p / "e5.py").exists()] or E5_DIRS)
    sys.path.insert(0, str(src))
    import e5
    plan = json.loads((E5_ROOT / "plan_locked.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    e5.out_root = lambda: OUT
    e5.locked = lambda: plan
    e5.data_yaml = data_yaml
    for r, v in run_table().items():
        e5.RUNS[r] = {"model": v["model"], "seed": v["seed"], "data": v["data"]}
    _E5 = e5
    return e5


# ---------------------------------------------------------------- gate
def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def jdump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def x2_s17_rule(bdd: float, ap7_x2: float, ap7_db: float, g1: float = G1, gain: float = GAIN_VS_DB) -> tuple[bool, str]:
    """run_x2.sh: seeds 29 and 43 run only if X2_s17 alone passes keep_bdd and fold B AP7 >= D-b + 0.03."""
    if bdd < g1:
        return False, "X2_s17 BDD val 7-class mAP50 %.4f < %.4f (keep_bdd)" % (bdd, g1)
    if ap7_x2 < ap7_db + gain:
        return False, "X2_s17 fold B AP7 %.4f < D-b %.4f + %.2f" % (ap7_x2, ap7_db, gain)
    return True, "X2_s17 passes keep_bdd (%.4f >= %.4f) and AP7 %.4f >= D-b %.4f + %.2f" % (bdd, g1, ap7_x2, ap7_db, gain)


def evaluate(bdd: dict, frames: dict, ap_fn, draws: int = DRAWS, seed: int = SEED, g1: float = G1, gain: float = GAIN_VS_DB,
             x2_gain: float = X2_GAIN_VS_X1) -> dict:
    """Apply the protocol gates literally. bdd: run -> BDD val 7-class mAP50 (best.pt); frames: run -> fold B per-frame matches
    (must contain "D-b"). A family with fewer than its 3 seeds cannot pass (the gates are on the mean over seeds)."""
    if "D-b" not in frames:
        raise SystemExit("no D-b fold B result")
    ap = {r: float(ap_fn(f)) for r, f in frames.items()}
    fams: dict[str, dict] = {}
    for fam, runs in FAMILIES.items():
        have = [r for r in runs if r in frames and bdd.get(r) is not None]
        f: dict = {"runs": runs, "have": have, "complete": len(have) == len(runs)}
        if have:
            bm, am = mean([bdd[r] for r in have]), mean([ap[r] for r in have])
            f["bdd_per_run"] = {r: bdd[r] for r in have}
            f["ap7_per_run"] = {r: ap[r] for r in have}
            f["keep_bdd"] = {"value": bm, "threshold": g1, "pass": bool(f["complete"] and bm >= g1)}
            boot = FB.paired_session_bootstrap([frames[r] for r in have], [frames["D-b"]], ap_fn, draws, seed)
            f["a73_gain"] = {"ap7_mean": am, "d_b": ap["D-b"], "diff": boot["mean"], "threshold": gain, "ci95": boot["ci95"],
                             "pass": bool(f["complete"] and boot["mean"] >= gain and boot["ci_above_zero"]), "bootstrap": boot}
        fams[fam] = f
    x2_vs_x1 = None
    if fams["X1"]["complete"] and fams["X2"]["complete"]:
        boot = FB.paired_session_bootstrap([frames[r] for r in FAMILIES["X2"]], [frames[r] for r in FAMILIES["X1"]], ap_fn, draws, seed)
        x2_vs_x1 = {"diff": boot["mean"], "threshold": x2_gain, "ci95": boot["ci95"],
                    "pass": bool(boot["mean"] >= x2_gain and boot["ci_above_zero"]), "bootstrap": boot}

    def passes(fam: str) -> bool:
        f = fams[fam]
        return bool(f.get("keep_bdd", {}).get("pass") and f.get("a73_gain", {}).get("pass"))

    x1_pass = passes("X1")
    x2_pass = bool(passes("X2") and x2_vs_x1 and x2_vs_x1["pass"])
    winner = "X2" if x2_pass else "X1" if x1_pass else None
    return {"families": fams, "X2_vs_X1": x2_vs_x1, "X1_pass": x1_pass, "X2_pass": x2_pass, "winner": winner, "pass": bool(winner),
            "ap7": ap, "bootstrap": {"draws": draws, "seed": seed, "group_by": "session", "pairing": "same resampled sessions for every series"}}


def autopilot_line(res: dict) -> dict:
    """The one-line JSON for the autopilot gate_cmd contract: pass, metric, value, threshold, note."""
    fams = res["families"]
    pick = res["winner"] or max((f for f in fams if "a73_gain" in fams[f]), key=lambda f: fams[f]["a73_gain"]["diff"], default=None)
    value = fams[pick]["a73_gain"]["diff"] if pick else None
    notes = []
    for fam in fams:
        f = fams[fam]
        if "a73_gain" not in f:
            notes.append("%s: no runs" % fam)
            continue
        notes.append("%s %d/3 seeds, BDD mean %.4f (>= %.4f %s), AP7 gain %+.4f CI [%+.4f, %+.4f] (>= %.2f %s)" % (
            fam, len(f["have"]), f["keep_bdd"]["value"], G1, "ok" if f["keep_bdd"]["pass"] else "no", f["a73_gain"]["diff"],
            *f["a73_gain"]["ci95"], GAIN_VS_DB, "ok" if f["a73_gain"]["pass"] else "no"))
    if res["X2_vs_X1"]:
        notes.append("X2-X1 %+.4f CI [%+.4f, %+.4f] (>= %.2f %s)" % (res["X2_vs_X1"]["diff"], *res["X2_vs_X1"]["ci95"], X2_GAIN_VS_X1,
                                                                  "ok" if res["X2_vs_X1"]["pass"] else "no"))
    notes.append("winner %s; parity A/C/D and phone F15 are measured elsewhere, not checked here" % res["winner"])
    return {"pass": bool(res["pass"]), "metric": BOOT_METRIC + (" (%s)" % pick if pick else ""), "value": value,
            "threshold": GAIN_VS_DB, "note": "; ".join(notes)}


def load_gate_inputs() -> tuple[dict, dict, dict, object]:
    """bdd, frames, tflite info for every run that has results, plus the scorer's ap7 function."""
    lib = FB.scoring_lib()
    bdd, frames, tfl = {}, {}, {}
    for r, name in (("D-b", "e5db"), ("D-d", "e5dd")):
        frames[r] = FB.load_score_frames(EXISTING_SCORES / ("%s_testB_remapon.json" % name), lib.cluster_of)
        res = json.loads((E5_ROOT / r / "result.json").read_text(encoding="utf-8"))
        bdd[r] = float(res["pt"]["mAP50"])
        tfl[r] = {k: v.get("mAP50") for k, v in (res.get("tflite") or {}).items()}
    for r in RUNS:
        rd = OUT / r
        if (rd / "result.json").exists():
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            if "pt" in res:
                bdd[r] = float(res["pt"]["mAP50"])
                tfl[r] = {k: v.get("mAP50") for k, v in (res.get("tflite") or {}).items()}
        if (rd / "foldb.json").exists():
            frames[r] = json.loads((rd / "foldb.json").read_text(encoding="utf-8"))["per_frame"]
    return bdd, frames, tfl, lib.ap7


# ---------------------------------------------------------------- subcommands
def cmd_train(run: str) -> None:
    run_dir(run).mkdir(parents=True, exist_ok=True)
    e5_module().train(run)


def cmd_val(run: str) -> None:
    run_dir(run)
    e5_module().val(run)


def cmd_tflite(run: str) -> None:
    run_dir(run)
    e5_module().tflite(run)


def cmd_val_tflite(run: str) -> None:
    run_dir(run)
    e5_module().val_tflite(run)


def cmd_foldb(run: str) -> None:
    doc = FB.run_foldb(run, RUNS[run]["seed"], run_dir(run))
    print(json.dumps({"run": run, "ap7": doc["ap7"], "n_frames": doc["n_frames"]}))


def cmd_gate() -> None:
    bdd, frames, tfl, ap_fn = load_gate_inputs()
    res = evaluate(bdd, frames, ap_fn)
    check = {r: {"measured": res["ap7"][r], "registered": v, "match": abs(res["ap7"][r] - v) < 0.001} for r, v in REGISTERED_AP7.items()}
    res.update({"schema": "a73_adapt_gate_v1", "protocol": "docs/reports/object/a73_adapt_v1.json", "scorer_check": check,
                "bdd_val_7class_mAP50_pt": bdd, "tflite_mAP50": tfl,
                "not_checked_here": {"parity": "TFLite fp16 544x960 parity A/C/D as app_test_protocol_v1 (device test)",
                                     "phone": "F15 = F13 with the winning detector (T10, L3, det_rate >= 5 on 3 runs)"},
                "x2_stop": json.loads((OUT / "x2_stop.json").read_text(encoding="utf-8")) if (OUT / "x2_stop.json").exists() else None})
    line = autopilot_line(res)
    res["autopilot"] = line
    jdump(OUT / "gate.json", res)
    print(json.dumps(line))


def cmd_x2_check() -> int:
    run = "X2_s17"
    res = json.loads((OUT / run / "result.json").read_text(encoding="utf-8"))
    fb = json.loads((OUT / run / "foldb.json").read_text(encoding="utf-8"))
    lib = FB.scoring_lib()
    ap_db = float(lib.ap7(FB.load_score_frames(EXISTING_SCORES / "e5db_testB_remapon.json", lib.cluster_of)))
    ok, reason = x2_s17_rule(float(res["pt"]["mAP50"]), float(fb["ap7"]), ap_db)
    doc = {"rule": "seeds 29 and 43 only if X2_s17 alone passes keep_bdd and fold B AP7 >= D-b + 0.03", "reason": reason, "continue": ok,
           "x2_s17_bdd_mAP50": res["pt"]["mAP50"], "keep_bdd_threshold": G1, "x2_s17_ap7": fb["ap7"], "d_b_ap7": ap_db,
           "required_ap7": ap_db + GAIN_VS_DB}
    print(json.dumps(doc))
    jdump(OUT / "x2_check.json", doc)
    if not ok:
        jdump(OUT / "x2_stop.json", doc)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "val", "tflite", "val_tflite", "foldb"):
        sub.add_parser(name).add_argument("--run", required=True, choices=sorted(RUNS))
    sub.add_parser("gate")
    sub.add_parser("x2_check")
    args = ap.parse_args(argv)
    if args.cmd == "gate":
        cmd_gate()
    elif args.cmd == "x2_check":
        return cmd_x2_check()
    else:
        {"train": cmd_train, "val": cmd_val, "tflite": cmd_tflite, "val_tflite": cmd_val_tflite, "foldb": cmd_foldb}[args.cmd](args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
