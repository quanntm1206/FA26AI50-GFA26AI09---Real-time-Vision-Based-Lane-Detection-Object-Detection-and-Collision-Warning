"""amendment 68 h1_precondition: geo_hold_replay with the app defaults (H0) vs the app is_lead of the same tracks.csv rows.

Pass: share of rows with equal is_lead >= 0.95 and recall of the app lead rows >= 0.95 (pooled over the runs).

  python scripts/phone/a68_lead_parity.py --app-runs /mnt/e/week_runs/a58/t11/runs --mirror /mnt/e/week_runs/a68/replay/leads_H0 --out parity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SHARE = 0.95


def compare(app: pd.Series, mir: pd.Series) -> dict:
    a = pd.to_numeric(app, errors="coerce").fillna(0).astype(int).to_numpy() == 1
    m = pd.to_numeric(mir, errors="coerce").fillna(0).astype(int).to_numpy() == 1
    if len(a) != len(m):
        raise ValueError(f"row count differs: app {len(a)} mirror {len(m)}")
    return {"rows": int(len(a)), "equal": int(np.sum(a == m)), "app_lead": int(a.sum()), "both_lead": int(np.sum(a & m)),
            "mirror_lead": int(m.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--app-runs", type=Path, required=True)
    ap.add_argument("--mirror", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    per = {}
    for run in sorted(p for p in a.app_runs.iterdir() if (p / "tracks.csv").is_file()):
        mp = a.mirror / run.name / "tracks.csv"
        if not mp.is_file():
            continue
        per[run.name] = compare(pd.read_csv(run / "tracks.csv", usecols=["is_lead"])["is_lead"],
                                pd.read_csv(mp, usecols=["is_lead"])["is_lead"])
    tot = {k: sum(v[k] for v in per.values()) for k in ("rows", "equal", "app_lead", "both_lead", "mirror_lead")}
    share = tot["equal"] / tot["rows"] if tot["rows"] else 0.0
    recall = tot["both_lead"] / tot["app_lead"] if tot["app_lead"] else 0.0
    res = {"per_run": per, "total": tot, "share_equal": share, "lead_recall": recall,
           "pass": bool(share >= MIN_SHARE and recall >= MIN_SHARE)}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("share_equal", "lead_recall", "pass")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
