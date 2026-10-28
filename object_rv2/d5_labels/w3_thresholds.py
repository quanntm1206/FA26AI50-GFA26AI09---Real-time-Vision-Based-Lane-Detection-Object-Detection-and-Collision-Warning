"""W3 (pre-registered, docs/reports/review2/w2_w3_preregistration.md): per-class confidence thresholds for a model family,
cross-fit on the two A73 test folds of GT4. Uses the scorer's per_frame lists (conf / tp / fp / label per prediction at
conf >= 0.25, IoU 0.5, remap on), so a threshold only removes predictions (matches of the kept ones are taken as scored;
grid therefore starts at 0.25, not 0.20 as written in the pre-registration: lower thresholds need a re-score).
Search on fold S: coordinate ascent over the 7 classes (grid 0.25..0.60 step 0.05, 3 passes) maximising pooled 7-class F1
of the family (sum over its 3 seeds) subject to recall drop <= 1 point vs all-0.25. Apply to the other fold T: FP and
recall change vs all-0.25 with a paired session-cluster bootstrap (2000, seed 17).
  python w3_thresholds.py --family D1 [--gt gt4] --out D:/FA26AI71_d4/d5/w3_thresholds_D1.json"""
import argparse, glob, json, os, random
from pathlib import Path

D = Path(r"D:\FA26AI71_d4") if os.name == "nt" else Path("/mnt/d/FA26AI71_d4")
SEVEN = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
TR = {"A": "B", "B": "A"}
GRID = [round(0.25 + 0.05 * i, 2) for i in range(8)]


def family_files(gt, f, fam):
    s = D / f"eval_{gt}_{f}/scores"
    pats = {"D1": [str(s / f"d1_rfs_test{f}_remapon.json")] + sorted(glob.glob(str(s / f"d1s*_test{f}_remapon.json"))),
            "D4_7c": sorted(glob.glob(str(s / f"d47c_{TR[f]}s*_test{f}_remapon.json")))}[fam]
    assert len(pats) == 3, pats
    return pats


def load(files):
    """list of (session, n_obj7, [(label, conf, tp)]) per frame per seed file"""
    rows = []
    for p in files:
        for fr in json.loads(Path(p).read_text())["per_frame"]:
            n7 = sum(v for k, v in fr["n_obj_by_class"].items() if k in SEVEN)
            preds = [(l, c, t) for l, c, t in zip(fr["label"], fr["conf"], fr["tp"]) if l in SEVEN]
            rows.append((fr["frame_file"].split("/")[0], n7, preds))
    return rows


def counts(rows, th):
    tp = fp = n = 0
    for _, n7, preds in rows:
        n += n7
        for l, c, t in preds:
            if c >= th[l]:
                tp += t; fp += 1 - t
    return tp, fp, n


def f1(tp, fp, n):
    return 2 * tp / (2 * tp + fp + (n - tp)) if n else 0.0


def class_tp(rows, c, t):
    return sum(tp for _, _, p in rows for l, cf, tp in p if l == c and cf >= t)


def search(rows, class_guard=None):
    """class_guard (W3b addendum, exploratory): each class keeps >= (1 - class_guard) of its all-0.25 true positives."""
    base = {c: 0.25 for c in SEVEN}
    tp0, fp0, n0 = counts(rows, base); r0 = tp0 / n0
    tpc0 = {c: class_tp(rows, c, 0.25) for c in SEVEN}
    th = dict(base)
    for _ in range(3):
        for c in SEVEN:
            best = (f1(*counts(rows, th)), th[c])
            for g in GRID:
                if class_guard is not None and class_tp(rows, c, g) < (1 - class_guard) * tpc0[c]:
                    continue
                cand = {**th, c: g}; tp, fp, n = counts(rows, cand)
                if r0 - tp / n <= 0.01 and f1(tp, fp, n) > best[0] + 1e-12:
                    best = (f1(tp, fp, n), g)
            th[c] = best[1]
    return th


def boot(rows, th, draws=2000, seed=17):
    base = {c: 0.25 for c in SEVEN}
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    sess = sorted(by); rng = random.Random(seed); dfp, drec = [], []
    for _ in range(draws):
        s = [r for k in (rng.choice(sess) for _ in sess) for r in by[k]]
        tp0, fp0, n = counts(s, base); tp1, fp1, _ = counts(s, th)
        dfp.append(fp1 - fp0); drec.append((tp1 - tp0) / n if n else 0.0)
    q = lambda v: [sorted(v)[int(0.025 * draws)], sorted(v)[int(0.975 * draws) - 1]]
    tp0, fp0, n = counts(rows, base); tp1, fp1, _ = counts(rows, th)
    per = {}
    for c in SEVEN:   # reported, not decisive: per-class recall / FP change (truth counts per class from n_obj_by_class)
        keep = lambda l: l == c
        t0 = sum(t for _, _, p in rows for l, cf, t in p if keep(l) and cf >= 0.25)
        t1 = sum(t for _, _, p in rows for l, cf, t in p if keep(l) and cf >= th[c])
        f0 = sum(1 - t for _, _, p in rows for l, cf, t in p if keep(l) and cf >= 0.25)
        f1_ = sum(1 - t for _, _, p in rows for l, cf, t in p if keep(l) and cf >= th[c])
        per[c] = {"tp_base": t0, "tp_new": t1, "fp_base": f0, "fp_new": f1_}
    return {"per_class": per, "fp_base": fp0, "fp_new": fp1, "fp_diff": fp1 - fp0, "fp_diff_ci95": q(dfp),
            "recall_base": tp0 / n, "recall_new": tp1 / n, "recall_diff": (tp1 - tp0) / n, "recall_diff_ci95": q(drec),
            "f1_base": f1(tp0, fp0, n), "f1_new": f1(tp1, fp1, n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=["D1", "D4_7c"], required=True)
    ap.add_argument("--gt", default="gt4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--class-guard", type=float, default=None,
                    help="W3b (exploratory addendum): max relative TP loss per class, e.g. 0.05")
    a = ap.parse_args()
    out = {"note": __doc__, "family": a.family, "gt": a.gt, "class_guard": a.class_guard, "crossfit": {}}
    ok = []
    for s in "AB":
        t = TR[s]
        th = search(load(family_files(a.gt, s, a.family)), a.class_guard)
        held = boot(load(family_files(a.gt, t, a.family)), th)
        acc = held["fp_diff_ci95"][1] < 0 and held["recall_diff"] >= -0.01
        out["crossfit"][f"search_{s}_apply_{t}"] = {"thresholds": th, "held_out": held, "pass": acc}
        ok.append(acc)
        print(f"search {s} -> apply {t}: {th}\n  FP {held['fp_base']} -> {held['fp_new']} CI {held['fp_diff_ci95']}  "
              f"recall {held['recall_base']:.4f} -> {held['recall_new']:.4f}  F1 {held['f1_base']:.4f} -> {held['f1_new']:.4f}  pass {acc}")
    out["accept"] = all(ok)
    a.out.write_text(json.dumps(out, indent=1))
    print("ACCEPT", out["accept"])


if __name__ == "__main__":
    main()
