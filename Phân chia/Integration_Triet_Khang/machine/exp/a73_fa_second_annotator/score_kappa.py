"""Cohen's kappa between LLM labels and human second annotator."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("TRUE_HAZARD", "FALSE", "UNCLEAR")


def cohen_kappa(y1: list[str], y2: list[str]) -> dict:
    assert len(y1) == len(y2) and y1
    n = len(y1)
    # confusion
    idx = {l: i for i, l in enumerate(LABELS)}
    mat = [[0] * len(LABELS) for _ in LABELS]
    for a, b in zip(y1, y2):
        if a not in idx or b not in idx:
            continue
        mat[idx[a]][idx[b]] += 1
    # observed agreement
    po = sum(mat[i][i] for i in range(len(LABELS))) / n
    # expected
    r = [sum(mat[i][j] for j in range(len(LABELS))) / n for i in range(len(LABELS))]
    c = [sum(mat[i][j] for i in range(len(LABELS))) / n for j in range(len(LABELS))]
    pe = sum(ri * ci for ri, ci in zip(r, c))
    kappa = 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)
    return {"n": n, "po": po, "pe": pe, "kappa": kappa, "labels": list(LABELS), "confusion": mat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-labels", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True, help="blind_map_PRIVATE.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    private = json.loads(a.map.read_text(encoding="utf-8"))
    human = {}
    with a.human_labels.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip().upper()
            if lab:
                human[row["clip_id"]] = lab
    y1, y2, used = [], [], []
    missing_llm = missing_human = 0
    for item in private:
        cid = item["clip_id"]
        llm = item.get("llm_label")
        if isinstance(llm, dict):
            llm_l = str(llm.get("label") or llm.get("category") or "").upper()
        else:
            llm_l = str(llm or "").upper()
        hum = human.get(cid, "")
        if not llm_l:
            missing_llm += 1
            continue
        if not hum:
            missing_human += 1
            continue
        if llm_l not in LABELS or hum not in LABELS:
            continue
        y1.append(llm_l)
        y2.append(hum)
        used.append(cid)
    if not y1:
        raise SystemExit("no paired labels; check map llm fields and human csv")
    out = {
        "schema": "a73-fa-second-annotator-kappa-v1",
        "paired_n": len(y1),
        "missing_llm": missing_llm,
        "missing_human": missing_human,
        "human_label_counts": dict(Counter(y2)),
        "llm_label_counts": dict(Counter(y1)),
        **cohen_kappa(y1, y2),
    }
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
