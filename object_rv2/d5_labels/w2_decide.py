"""W2 and R5 decision, exactly as in docs/reports/review2/w2_w3_preregistration.md (rule, addenda 2026-10-30, 2026-10-31, 2026-11-02).
W2: AP7(candidate) - AP7(D1) CI95 > 0 in both test folds, BDD7 >= 0.3747 on every run, KITTI no-harm, latency. Several accepted: highest fold-mean AP7.
R5: AP5(R5) - AP5(D4-7c) > 0 on both folds and CI95 > 0 on at least one, motorcycle and rider AP drop <= 1 point on every fold, BDD 5-class mAP50
drop <= 1 point, KITTI no-harm. Sensitivity blocks never change a verdict. Run in the WSL venv after eval_w2.sh, w2_bdd5.py and box_for_ttc.py.
  python w2_decide.py --kitti /mnt/d/FA26AI71_d4/w4/kitti_w2.json --bdd5 /mnt/d/FA26AI71_d4/w4/bdd5_val_v1.json --out /mnt/d/FA26AI71_d4/w2_decision.json"""
import argparse, glob, json, statistics as st, sys
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_d4/docs/reports/review2/charts")
import seven_class_lib as SC  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
TR = {"A": "B", "B": "A"}
SEVEN = SC.SEVEN
S5 = ("rider", "car", "truck", "bus", "motorcycle")
BDD7_MIN = 0.3747
LATENCY = {"R1": {"total_p95_ms": 7.56, "limit_ms": 8.48, "pass": True}, "R3": {"note": "same architecture and imgsz as D1", "pass": True}}


def family(root, f):
    tr = TR[f]
    fam = {"D1": [str(root / f"d1_rfs_test{f}_remapon.json")] + sorted(glob.glob(str(root / f"d1s*_test{f}_remapon.json"))),
           "D4_7c": sorted(glob.glob(str(root / f"d47c_{tr}s*_test{f}_remapon.json")))}
    for c in ("r1", "r3", "r5"):
        fam[c.upper()] = sorted(glob.glob(str(root / f"w2{c}_{tr}s*_test{f}_remapon.json")))
    assert all(len(v) == 3 for v in fam.values()), fam
    return fam


def with_classes(classes, fn, *args):
    keep = SC.SEVEN
    SC.SEVEN = classes
    try:
        return fn(*args)
    finally:
        SC.SEVEN = keep


def boot(left, right, classes):
    return with_classes(classes, SC.boot, SC.frames(left), SC.frames(right), "session")


def loso(left, right, classes):
    """Point difference with each session cluster left out. Reports whether the sign of the full estimate survives."""
    a, b = SC.frames(left), SC.frames(right)
    al = SC.FA._align(a + b)
    L, R = al[:len(a)], al[len(a):]
    ff = [x["frame_file"] for x in L[0]]
    cl = sorted({SC.cluster_of(x) for x in ff})

    def diff(idx):
        return float(st.mean(SC.ap7([s[i] for i in idx]) for s in L) - st.mean(SC.ap7([s[i] for i in idx]) for s in R))

    def run():
        full = diff(range(len(ff)))
        each = {c: diff([i for i, x in enumerate(ff) if SC.cluster_of(x) != c]) for c in cl}
        return {"full": full, "clusters": len(cl), "min": min(each.values()), "max": max(each.values()),
                "sign_flips": sorted(c for c, v in each.items() if v * full <= 0)}

    return with_classes(classes, run)


def per_class(paths):
    rows = {}
    for p in paths:
        for c, v in json.loads(Path(p).read_text())["per_class"].items():
            rows.setdefault(c, []).append(v["ap"])
    return {c: st.mean(v) for c, v in rows.items()}


def unjudged(paths):
    return sum(json.loads(Path(p).read_text())["unjudged"] for p in paths)


def bdd7(cand):
    out = {}
    for r in sorted(glob.glob(str(D / f"runs_w2/w2_{cand.lower()}_fold*_s*/result.json"))):
        pc = json.loads(Path(r).read_text())["metrics_val"]["per_class_mAP50_95"]
        out[Path(r).parent.name] = st.mean(float(pc[c]) for c in SEVEN)
    assert len(out) == 6, out
    return {"runs": out, "pass": all(v >= BDD7_MIN for v in out.values())}


def kitti(doc, cand):
    """Candidate seed-17 of each train fold against D1: upper CI of TTC MAE difference <= +10% of D1, lower CI of first-seen difference >= -5 m."""
    d1 = doc["models"]["d1"]["ttc_mae_s"]
    rows = {}
    for tr in "AB":
        k = doc["diff_vs_first"][f"{cand.lower()}{tr}-d1"]
        rows[tr] = {"ttc_mae": k["ttc_mae_s"], "first_seen": k["first_seen_median_m"],
                    "pass": k["ttc_mae_s"]["ci95"][1] <= 0.10 * d1 and k["first_seen_median_m"]["ci95"][0] >= -5.0}
    return {"folds": rows, "pass": all(r["pass"] for r in rows.values())}


def sensitivity(gt, conf=""):
    out = {}
    for f in "AB":
        fam = family(D / f"eval_w2_{gt}{conf}_{f}/scores", f)
        out[f] = {"R1_minus_D1_ap7": boot(fam["R1"], fam["D1"], SEVEN), "R3_minus_D1_ap7": boot(fam["R3"], fam["D1"], SEVEN),
                  "R5_minus_D4_7c_ap5": boot(fam["R5"], fam["D4_7c"], S5), "R5_minus_D1_ap5": boot(fam["R5"], fam["D1"], S5)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="gt4w2")
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--bdd5", type=Path, required=True)
    ap.add_argument("--r5-cost", type=Path, default=D / "d5/r5_cost_v1.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    kdoc = json.loads(a.kitti.read_text())
    bdd5 = json.loads(a.bdd5.read_text())
    out = {"note": __doc__, "gt": a.gt, "provisional": True, "provisional_reason": "agent verdicts not yet checked by the blind human sample", "folds": {}}
    for f in "AB":
        fam = family(D / f"eval_w2_{a.gt}_{f}/scores", f)
        row = {k: with_classes(SEVEN, SC.fam, v) for k, v in fam.items() if k != "R5"}
        row["ap5"] = {k: with_classes(S5, SC.fam, v) for k, v in fam.items()}
        row["per_class"] = {k: per_class(v) for k, v in fam.items()}
        row["unjudged_boxes"] = {k: unjudged(v) for k, v in fam.items() if k in ("R1", "R3", "R5")}
        for c in ("R1", "R3"):
            row[f"{c}_minus_D1"] = boot(fam[c], fam["D1"], SEVEN)
            row[f"{c}_minus_D4_7c"] = boot(fam[c], fam["D4_7c"], SEVEN)
            row[f"{c}_loso"] = loso(fam[c], fam["D1"], SEVEN)
        row["R5_minus_D4_7c_ap5"] = boot(fam["R5"], fam["D4_7c"], S5)
        row["R5_minus_D1_ap5"] = boot(fam["R5"], fam["D1"], S5)
        row["R5_loso"] = loso(fam["R5"], fam["D4_7c"], S5)
        out["folds"][f] = row
    F = out["folds"]
    cands = {}
    for c in ("R1", "R3"):
        ci = all(F[f][f"{c}_minus_D1"]["ci_above_zero"] for f in "AB")
        g = {"bdd7": bdd7(c), "kitti": kitti(kdoc, c), "latency": LATENCY[c]}
        cands[c] = {"ci_above_zero_both_folds": ci, **g, "accepted": ci and all(v["pass"] for v in g.values()),
                    "fold_mean_ap7": st.mean(F[f][c]["mean"] for f in "AB")}
    ok = [c for c, v in cands.items() if v["accepted"]]
    out["w2"] = {"candidates": cands, "winner": max(ok, key=lambda c: cands[c]["fold_mean_ap7"]) if ok else None}

    def bdd5_mean(prefix):
        rows = [v["mAP50_5"] for k, v in bdd5.items() if k.startswith(prefix)]
        assert len(rows) == 3, (prefix, rows)
        return st.mean(rows)

    d = {f: F[f]["R5_minus_D4_7c_ap5"] for f in "AB"}
    drops = {f: {c: F[f]["per_class"]["D4_7c"][c] - F[f]["per_class"]["R5"][c] for c in ("motorcycle", "rider")} for f in "AB"}
    bd = {tr: bdd5_mean(f"d4_7c_fold{tr}_") - bdd5_mean(f"w2_r5_fold{tr}_") for tr in "AB"}
    k5 = kitti(kdoc, "R5")
    rules = {"ap5_positive_both_folds": all(v["mean"] > 0 for v in d.values()), "ci_above_zero_one_fold": any(v["ci_above_zero"] for v in d.values()),
             "motorcycle_rider_drop_le_1pt": all(v <= 0.01 for r in drops.values() for v in r.values()), "bdd5_drop_le_1pt": all(v <= 0.01 for v in bd.values()),
             "kitti_no_harm": k5["pass"]}
    win = all(rules.values())
    out["r5_verdict"] = {"verdict": "WIN" if win else "NO-WIN", "rules": rules, "ap5_diff": d, "class_drops": drops, "bdd5_drop_by_train_fold": bd, "kitti": k5,
                         "provisional": True}
    out["r5_runtime_eligible"] = {"ci_above_zero_vs_D1_both_folds": all(F[f]["R5_minus_D1_ap5"]["ci_above_zero"] for f in "AB"), "needs_user_decision": True}
    out["r5_safety_cost"] = json.loads(a.r5_cost.read_text()) if a.r5_cost.exists() else None
    sens = {}
    for name, gt, conf in (("gt4w2s", "gt4w2s", ""), ("gt3c", "gt3c", ""), ("min_conf_0.15", a.gt, "_c15")):
        if glob.glob(str(D / f"eval_w2_{gt}{conf}_A/scores/*_remapon.json")):
            sens[name] = sensitivity(gt, conf)
    out["sensitivity"] = sens
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"w2_winner": out["w2"]["winner"], "accepted": {c: v["accepted"] for c, v in cands.items()}, "r5": out["r5_verdict"]["verdict"], "r5_rules": rules,
                      "r5_runtime_eligible": out["r5_runtime_eligible"], "sensitivity": sorted(sens)}, indent=1))


if __name__ == "__main__":
    main()
