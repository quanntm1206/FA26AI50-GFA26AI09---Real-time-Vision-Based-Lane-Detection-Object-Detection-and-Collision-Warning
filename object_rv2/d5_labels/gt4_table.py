"""W1 / D5 step 4b: AP7 table of every model family on GT3c (old standard), GT4 (GT3c + all D5 agent verdicts) and GT4s
(sure-only verdicts), same AP7 + paired session-cluster bootstrap code as d4_7c_decide.py (seven_class_lib), remap on.
GT3c rows must reproduce taskC/d4_7c_decision.json (printed check). Writes D/d5/gt4_table_v1.json. Run in the WSL venv.
  python gt4_table.py"""
import glob, json, sys
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_d4/docs/reports/review2/charts")
import seven_class_lib as SC  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
TR = {"A": "B", "B": "A"}


def families(g, f):
    s = D / f"eval_{g}_{f}/scores"
    fam = {"D4_7c": sorted(glob.glob(str(s / f"d47c_{TR[f]}s*_test{f}_remapon.json"))),
           "D1": [str(s / f"d1_rfs_test{f}_remapon.json")] + sorted(glob.glob(str(s / f"d1s*_test{f}_remapon.json"))),
           "D4_10c": sorted(glob.glob(str(s / f"d4_fold{TR[f]}_s*_maskon_remapon.json"))),
           "Control": sorted(glob.glob(str(s / f"ctl*_test{f}_remapon.json")))}
    assert all(len(v) == 3 for v in fam.values()), fam
    return fam


out = {"note": __doc__, "gt": {}}
for g in ("gt3c", "gt4", "gt4s"):
    for f in "AB":
        fam = families(g, f)
        row = {k: SC.fam(v) for k, v in fam.items()}
        for a, b in (("D4_7c", "D1"), ("D4_10c", "D1"), ("D4_7c", "Control"), ("D1", "Control")):
            row[f"{a}_minus_{b}"] = SC.boot(SC.frames(fam[a]), SC.frames(fam[b]), "session")
        out["gt"].setdefault(g, {})[f] = row
ref = json.loads((D / "taskC/d4_7c_decision.json").read_text())
for f in "AB":
    a, b = out["gt"]["gt3c"][f]["D4_7c_minus_D1"]["mean"], ref["folds"][f]["primary_d47c_minus_D1"]["mean"]
    print(f"repro GT3c fold {f}: D4_7c-D1 {a:+.4f} vs decision {b:+.4f}", "OK" if abs(a - b) < 1e-9 else "MISMATCH")
(D / "d5/gt4_table_v1.json").write_text(json.dumps(out, indent=1))
for g, folds in out["gt"].items():
    for f, row in folds.items():
        print(f"== {g} fold {f}")
        for k, v in row.items():
            if "ap7" in v:
                print("  %-22s AP7 %.4f ± %.4f" % (k, v["mean"], v["std"]))
            else:
                print("  %-22s %+.4f CI [%+.4f, %+.4f]" % (k, v["mean"], *v["ci95"]))
