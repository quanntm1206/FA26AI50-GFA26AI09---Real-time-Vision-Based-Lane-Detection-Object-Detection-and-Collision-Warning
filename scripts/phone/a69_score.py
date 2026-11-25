"""amendment 69 scoring of the 69a / 69b arms: LOSO vs B12 with loso_eval (pessimistic: unlabelled = invalid) and the optimistic bound
(every unlabelled onset cluster counted neutral), gate of amendment 68.

  python scripts/phone/a69_score.py --replay /mnt/e/week_runs/a69/replay --out /mnt/e/week_runs/a69/score
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import loso_eval as le
from a68_score import LABELS, make_view

ARMS = ["S17u", "S17s", "S18", "S4"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    view = make_view(a.replay, a.out / "view_B12", "B12", ARMS)
    labels = le.load_labels(LABELS)
    pes, unl = le.evaluate(view, labels)
    extra = pd.DataFrame({"segment": unl["segment"], "t_s": unl["t_s"], "label": "neutral_assumed", "threat_developed": ""})
    opt, _ = le.evaluate(view, pd.concat([labels, extra], ignore_index=True))
    unl.to_csv(a.out / "unlabelled.csv", index=False)
    (a.out / "loso_pessimistic.md").write_text(le.table(pes), encoding="utf-8")
    (a.out / "loso_optimistic.md").write_text(le.table(opt), encoding="utf-8")
    verdict = {arm: {"pessimistic": pes["fixes"][arm]["gate"]["pass"], "optimistic": opt["fixes"][arm]["gate"]["pass"],
                     "label_page_needed": pes["fixes"][arm]["gate"]["pass"] != opt["fixes"][arm]["gate"]["pass"]}
               for arm in ARMS if arm in pes["fixes"]}
    (a.out / "a69_score.json").write_text(json.dumps({"pessimistic": pes, "optimistic": opt, "verdict": verdict}, indent=1, default=float),
                                          encoding="utf-8")
    print(le.table(pes))
    print(le.table(opt))
    print(json.dumps(verdict, indent=1))
    print("unlabelled clusters:", len(unl))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
