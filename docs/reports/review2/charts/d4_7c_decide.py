"""D4-7c decision, exactly as pre-registered (docs/reports/review2/d4_7c_preregistration.md + addenda).
Primary: AP7(D4-7c, 3 seeds) - AP7(D1, seeds 17/29/43) on GT3c (GT3 + blind review of the D4-7c boxes, taskC/rescore_gt3c.sh), paired session-cluster bootstrap 2000 draws seed 17,
CI95 > 0 in BOTH test folds, AND every D4-7c run BDD7 >= 0.3747. Secondary: D4-7c - D4 10-class (same seeds), D4-7c -
Control. Sensitivity: without seed 43 (addenda). Unreviewed D4-7c boxes are excluded and counted (final only when 0).
Writes /mnt/d/FA26AI71_d4/taskC/d4_7c_decision.json (copy next to this script). Run in the WSL venv."""
import glob, json, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seven_class_lib as SC  # noqa: E402  (ap7 + boot, same code as seven_class.py)

D = Path("/mnt/d/FA26AI71_d4")
SEVEN = SC.SEVEN
TR = {"A": "B", "B": "A"}
out = {"note": __doc__, "folds": {}, "bdd7": {}}
for r in sorted(glob.glob(str(D / "runs_7c/d4_7c_fold*_s*_maskon/result.json")) +
                glob.glob(str(D / "results_7c/*/d4_7c_fold*_s*_maskon/result.json"))):
    pc = json.loads(Path(r).read_text())["metrics_val"]["per_class_mAP50_95"]
    out["bdd7"][Path(r).parent.name] = st.mean(float(pc[c]) for c in SEVEN)
out["bdd7_guard_pass"] = all(v >= 0.3747 for v in out["bdd7"].values()) and len(out["bdd7"]) == 6
ok = []
for f in ("A", "B"):
    g3 = D / f"eval_gt3c_{f}/scores"          # GT3c: GT3 + blind review of the D4-7c boxes; every model re-scored here
    s7 = sorted(glob.glob(str(g3 / f"d47c_{TR[f]}s*_test{f}_remapon.json")))
    d1 = [str(g3 / f"d1_rfs_test{f}_remapon.json")] + sorted(glob.glob(str(g3 / f"d1s*_test{f}_remapon.json")))
    d4 = sorted(glob.glob(str(g3 / f"d4_fold{TR[f]}_s*_maskon_remapon.json")))
    ctl = sorted(glob.glob(str(g3 / f"ctl*_test{f}_remapon.json")))
    assert len(s7) == 3 and len(d1) == 3 and len(d4) == 3 and len(ctl) == 3, (s7, d1, d4, ctl)
    unj = {Path(p).stem: json.loads(Path(p).read_text())["unjudged"] for p in s7}
    fo = out["folds"][f] = {"d4_7c": SC.fam(s7), "D1": SC.fam(d1), "D4_10c": SC.fam(d4), "Control": SC.fam(ctl),
                            "unjudged_d4_7c": unj,
                            "primary_d47c_minus_D1": SC.boot(SC.frames(s7), SC.frames(d1), "session"),
                            "d47c_minus_D4_10c": SC.boot(SC.frames(s7), SC.frames(d4), "session"),
                            "d47c_minus_Control": SC.boot(SC.frames(s7), SC.frames(ctl), "session"),
                            "sens_no_seed43_d47c_minus_D1": SC.boot(SC.frames([p for p in s7 if "s43" not in p]),
                                                                    SC.frames(d1), "session")}
    ok.append(fo["primary_d47c_minus_D1"]["ci_above_zero"])
out["unreviewed_boxes"] = sum(sum(v["unjudged_d4_7c"].values()) for v in out["folds"].values())
out["decision"] = {"primary_ci_above_zero_both_folds": all(ok), "bdd7_guard": out["bdd7_guard_pass"],
                   "accept_d4_7c": all(ok) and out["bdd7_guard_pass"],
                   "final": out["unreviewed_boxes"] == 0}
(D / "taskC/d4_7c_decision.json").write_text(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "d4_7c_decision.json").write_text(json.dumps(out, indent=1))
for f, fo in out["folds"].items():
    print(f"== test fold {f}  unjudged {fo['unjudged_d4_7c']}")
    for k, v in fo.items():
        if isinstance(v, dict) and "ci95" in v:
            print("  %-30s %+.4f CI [%+.4f, %+.4f]" % (k, v["mean"], *v["ci95"]))
        elif isinstance(v, dict) and "ap7" in v:
            print("  %-30s AP7 %.4f ± %.4f  %s" % (k, v["mean"], v["std"], [round(x, 4) for x in v["ap7"]]))
print("BDD7", {k: round(v, 4) for k, v in out["bdd7"].items()}, "guard", out["bdd7_guard_pass"])
print("DECISION", out["decision"], "unreviewed boxes", out["unreviewed_boxes"])
