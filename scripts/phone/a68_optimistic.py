"""amendment 68: optimistic bound of the LOSO level>=1 gate: every unlabelled onset cluster counted neutral (best case for each arm).

If an arm fails even here, owner labels of its unlabelled onsets cannot change its verdict (labels never restore a lost valid threat).

  python scripts/phone/a68_optimistic.py --score /mnt/e/week_runs/a68/score
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import loso_eval as le
from a68_score import LABELS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--score", type=Path, required=True)
    a = ap.parse_args(argv)
    labels = le.load_labels(LABELS)
    unl = pd.read_csv(a.score / "unlabelled.csv", dtype={"segment": str})
    extra = pd.DataFrame({"segment": unl["segment"], "t_s": unl["t_s"], "label": "neutral_assumed", "threat_developed": ""})
    lab = pd.concat([labels, extra], ignore_index=True)
    res = {}
    for v in ("B12", "H0"):
        view = a.score / f"view_{v}"
        if view.is_dir():
            out, _ = le.evaluate(view, lab)
            res[v] = out
            (a.score / f"loso_vs_{v}_optimistic.md").write_text(le.table(out), encoding="utf-8")
            print(le.table(out))
    (a.score / "a68_optimistic.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
