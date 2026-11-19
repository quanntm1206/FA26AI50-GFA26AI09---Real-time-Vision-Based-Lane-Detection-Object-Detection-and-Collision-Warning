"""R5 (docs/reports/review2/w2_w3_preregistration.md, addendum 2026-10-31): pooled AP on 5 classes (no pedestrian, bicycle).
  b0  : AP7 and AP5 of D1 and D4-7c on GT4 (the 2 classes dropped from the score only); no R5 needed.
  r5  : same on <gt> (default gt4w2) plus R5 and R5 - D4-7c on both test folds, paired session bootstrap, per-class AP.
Same AP and bootstrap code as gt4_table.py (seven_class_lib with its class set swapped). Run in the WSL venv.
  python ap5_table.py b0|r5 [--gt gt4w2] --out D:/FA26AI71_d4/d5/ap5_table_v1.json"""
import argparse, glob, json, statistics as st, sys
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_d4/docs/reports/review2/charts")
import seven_class_lib as L  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
S5 = ("rider", "car", "truck", "bus", "motorcycle")
PER_CLASS = S5 + ("pedestrian", "bicycle")


def patterns(fold):
    tr = "B" if fold == "A" else "A"
    return {"D1": f"d1*_test{fold}_remapon.json", "D4_7c": f"d47c_{tr}s*_test{fold}_remapon.json",
            "R5": f"w2r5_{tr}s*_test{fold}_remapon.json"}


def per_class(paths):
    rows = {}
    for p in paths:
        for c, v in json.loads(Path(p).read_text())["per_class"].items():
            if c in PER_CLASS:
                rows.setdefault(c, []).append(v)
    return {c: {"ap": st.mean(x["ap"] for x in v), "tp": st.mean(x["tp"] for x in v), "fp": st.mean(x["fp"] for x in v),
                "n_truth": v[0]["n_truth"]} for c, v in rows.items()}


def family(paths, classes):
    L.SEVEN = classes
    return L.fam(paths)


def diff(left, right, classes):
    L.SEVEN = classes
    return L.boot(L.frames(left), L.frames(right), "session")


def table(scores, fams):
    out = {}
    for fold in "AB":
        root, pats, row = D / scores.format(fold=fold) / "scores", patterns(fold), {}
        paths = {k: sorted(glob.glob(str(root / pats[k]))) for k in fams}
        for k, p in paths.items():
            if len(p) != 3:
                raise SystemExit(f"{k} fold {fold}: {len(p)} score files in {root}, expected 3")
            row[k] = {"ap7": family(p, ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")),
                      "ap5": family(p, S5), "per_class": per_class(p)}
        if "R5" in fams:
            row["R5_minus_D4_7c_ap5"] = diff(paths["R5"], paths["D4_7c"], S5)
        out[fold] = row
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("b0", "r5"))
    ap.add_argument("--gt", default="gt4w2")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    doc = json.loads(a.out.read_text()) if a.out.exists() else {"note": __doc__}
    if a.step == "b0":
        doc["b0_gt4"] = table("eval_gt4_{fold}", ("D1", "D4_7c"))
    else:
        doc["r5_" + a.gt] = table("eval_w2_" + a.gt + "_{fold}", ("D1", "D4_7c", "R5"))
    a.out.write_text(json.dumps(doc, indent=1))
    for key, tab in doc.items():
        if key != "note":
            for fold, row in tab.items():
                print(key, fold, {k: round(v["ap5"]["mean"], 4) for k, v in row.items() if "ap5" in v},
                      row.get("R5_minus_D4_7c_ap5", ""))
