"""amendment 75 addendum 75f: merge owner half 1 + owner review of half 2 -> labels_export_full_reviewed.csv, agreement vs second labeller,
per-system label shares from the reviewed labels (label-only part of score_all; the per-hour metrics need the run data).

  python scripts/ext75/merge_review.py --dir docs/reports/final_RP_data/a75_labels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LAB = ("valid", "invalid", "unsure")


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def rd(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("onset_id")


def agree(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    ids = [i for i in a.index if a.loc[i, "label"] and b.loc[i, "label"]]
    la, lb = [a.loc[i, "label"].lower() for i in ids], [b.loc[i, "label"].lower() for i in ids]
    ta = [(a.loc[i, "label"].lower() == "valid" and a.loc[i, "threat_developed"].lower() == "y") for i in ids]
    tb = [(b.loc[i, "label"].lower() == "valid" and b.loc[i, "threat_developed"].lower() == "y") for i in ids]
    vn = [i for i in ids if all(x.loc[i, "label"].lower() == "valid" and x.loc[i, "threat_developed"].lower() == "n" for x in (a, b))]
    na, nb = [a.loc[i, "nuisance"].lower() == "f" for i in vn], [b.loc[i, "nuisance"].lower() == "f" for i in vn]
    pct = lambda x, y: sum(p == q for p, q in zip(x, y)) / len(x)
    return {"n": len(ids), "label": {"pct": pct(la, lb), "kappa": kappa(la, lb)},
            "valid_threat": {"pct": pct(ta, tb), "kappa": kappa(ta, tb), "owner_y": sum(ta), "labeller2_y": sum(tb)},
            "nuisance_among_valid_n_both": {"n": len(vn), "pct": pct(na, nb), "kappa": kappa(na, nb), "owner_f": sum(na), "labeller2_f": sum(nb)},
            "label_counts_owner": {k: la.count(k) for k in LAB}, "label_counts_labeller2": {k: lb.count(k) for k in LAB}}


def shares(full: pd.DataFrame, mp: pd.DataFrame) -> dict:
    out: dict = {}
    m = mp.set_index("onset_id").join(full[["label", "threat_developed", "nuisance"]], how="inner")
    m = m[m.label.str.lower().isin(LAB)]
    for r in m.itertuples():
        lb = r.label.lower()
        nuis = lb == "valid" and r.threat_developed.lower() == "n" and r.nuisance.lower() == "f"
        for s in r.systems.split(";"):
            d = out.setdefault(s, {"n": 0, "invalid": 0, "valid": 0, "unsure": 0, "nuisance": 0})
            d["n"] += 1; d[lb] += 1; d["nuisance"] += int(nuis)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    d = ap.parse_args().dir
    h1, l2, rv = rd(d / "labels_export_half1.csv"), rd(d / "labels_export_half2_labeller2.csv"), rd(d / "labels_export_half2_owner_review.csv")
    ids = list(h1.index)
    rev_ids = [i for i in ids if int(i.split("_")[1]) >= 501]
    full = h1.copy()
    full.loc[rev_ids] = rv.loc[rev_ids]
    full.reset_index().to_csv(d / "labels_export_full_reviewed.csv", index=False)
    ag = agree(rv.loc[rev_ids], l2.loc[rev_ids])
    mp = pd.read_csv(d / "label_map_private.csv", dtype=str, keep_default_na=False)
    old = rd(d / "labels_export_full.csv")
    res = {"agreement_owner_review_vs_labeller2_0501_0984": ag,
           "unlabelled_in_reviewed_full": [i for i in ids if not full.loc[i, "label"]],
           "reviewed_full_counts": full.label.value_counts().to_dict(),
           "unreviewed_full_counts": old.label.value_counts().to_dict(),
           "owner_vs_labeller2_threat_y_share_valid": {
               "half1_owner": [int(((h1.label == "valid") & (h1.threat_developed == "y")).sum()), int((h1.label == "valid").sum())],
               "half2_review": [int(((rv.label == "valid") & (rv.threat_developed == "y")).sum()), int((rv.label == "valid").sum())]},
           "shares_reviewed": shares(full, mp), "shares_unreviewed": shares(old, mp)}
    (d / "agreement_75f.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if not k.startswith("shares")}, indent=1))


if __name__ == "__main__":
    main()
