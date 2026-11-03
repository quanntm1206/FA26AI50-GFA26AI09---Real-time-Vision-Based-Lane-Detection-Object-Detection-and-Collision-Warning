"""Checklist 1.2.4: Cohen's kappa between Claude pre-labels and the human (user), from data already collected.

1. H3 v2 lane marking type (A73/VN), blind subset: the user never saw Claude's label (51 frames, 102 boundaries).
   Also reported on the shown subset (pre-filled, so it measures acceptance, not independent agreement).
2. Lane events spot check: 20 random windows, user blind, Claude's original label before adoption.
Writes ch5_assets/kappa_v1.json (inputs copied to ch5_assets/labels/). Run: python t2_kappa.py
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "ch5_assets"
LAB = OUT / "labels"
H3V2 = Path("E:/FA26AI71_Quan/artifacts/lane/intrusion_next/fg_rv3_h3v2_a73_20261015")
LE = Path("E:/FA26AI71_Quan/artifacts/validation_v3/lane_events/review_test")
SRC = {"h3v2_labels_final.json": H3V2 / "labels_final_v1.json", "h3v2_claude_prelabels.csv": H3V2 / "claude_prelabels.csv",
       "le_user_spotcheck.json": LE / "user_spotcheck.json", "le_silver_labels.json": LE / "silver_labels.json"}
# marking classes: concrete types kept, the three "not scorable" answers kept separate
CAT = {"solid_single": "solid", "solid_double": "solid", "broken_single": "broken", "broken_double": "broken", "mixed": "mixed",
       "no_marking": "no_marking", "off_marking": "off_marking", "unsure": "unsure"}


def kappa(a: list[str], b: list[str]) -> dict:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / n ** 2
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "categories": cats}


def boot_kappa(groups: list[list[tuple[str, str]]], seed: int = 17, reps: int = 2000) -> list[float]:
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(reps):
        pick = [p for i in rng.integers(0, len(groups), len(groups)) for p in groups[i]]
        k = kappa([p[0] for p in pick], [p[1] for p in pick])["kappa"]
        if k is not None:
            ks.append(k)
    return [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]


def main() -> None:
    LAB.mkdir(parents=True, exist_ok=True)
    for name, src in SRC.items():
        shutil.copyfile(src, LAB / name)
    res: dict = {"schema": "fa26ai71-kappa-v1", "note": "rater A = Claude pre-label, rater B = user (human). Research labels, not a safety system."}

    lab = json.loads((LAB / "h3v2_labels_final.json").read_text(encoding="utf-8"))["labels"]
    pre = {r.split(",")[0]: r.split(",")[1:3] for r in (LAB / "h3v2_claude_prelabels.csv").read_text(encoding="utf-8").splitlines()[1:]}
    for subset in ("blind", "shown"):
        frames = [x for x in lab if x["blind"] == (subset == "blind")]
        groups = [[(CAT[pre[x["uid"]][i]], CAT[x[s]]) for i, s in enumerate(("left", "right"))] for x in frames]
        pairs = [p for g in groups for p in g]
        full = kappa([p[0] for p in pairs], [p[1] for p in pairs])
        full["ci95"] = boot_kappa(groups)
        typed = [p for p in pairs if p[0] in ("solid", "broken", "mixed") and p[1] in ("solid", "broken", "mixed")]
        res[f"h3v2_marking_{subset}"] = {"frames": len(frames), "all_categories": full,
                                         "both_typed": kappa([p[0] for p in typed], [p[1] for p in typed]) if typed else None,
                                         "confusion": dict(Counter(f"{a} -> {b}" for a, b in pairs if a != b))}

    sc = json.loads((LAB / "le_user_spotcheck.json").read_text(encoding="utf-8"))
    silver = json.loads((LAB / "le_silver_labels.json").read_text(encoding="utf-8"))
    claude, user = [], []
    for k, v in sc["answers"].items():
        c = silver[k]["lane_change"]
        if "Claude unsure" in silver[k].get("note", ""):  # silver was updated to the user's answer after the spot check
            c = "unsure"
        claude.append(c)
        user.append(v["lane_change"])
    le = kappa(claude, user)
    le["ci95"] = boot_kappa([[(a, b)] for a, b in zip(claude, user)])
    comparable = [(a, b) for a, b in zip(claude, user) if a != "unsure"]
    le["comparable_agreement"] = f"{sum(a == b for a, b in comparable)}/{len(comparable)}"
    res["lane_events_spotcheck"] = le

    (OUT / "kappa_v1.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "confusion"}, default=str)[:400])


if __name__ == "__main__":
    main()
