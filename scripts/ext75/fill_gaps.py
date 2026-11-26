"""amendment 75: add level-0 lead rows at the frames where a system wrote no lead row, so that loso_eval.run_onsets (lead level 0 -> >= 1
between consecutive lead rows) sees every warning onset. The tier-A ports and op_tierb.py only write a row when there is a lead / a warning,
so without this an onset right after a lead-less gap is missed (open-adas, which only writes warning rows, would show none).

The frame grid is the run's own row period (median diff of video_ms: 100 ms at 10 Hz, 50 ms for openpilot / flowpilot) from 0 to the last
video_ms; a grid time with no row within half a period gets one row (is_lead 1, level 0, other fields empty). Source runs are not modified;
output = <dst>/<run name>/{tracks.csv, run.json, headless.json}.

  python scripts/ext75/fill_gaps.py --src /mnt/f/a75_runs/OADAS_A/a73/replay --dst /mnt/f/a75_runs/OADAS_A/a73/replay_filled
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def fill(tr: pd.DataFrame) -> pd.DataFrame:
    vm = pd.to_numeric(tr.video_ms, errors="coerce").dropna().to_numpy()
    if len(vm) < 2:
        return tr
    u = np.unique(vm)
    step = float(np.median(np.diff(u))) if len(u) > 1 else 100.0
    step = 50.0 if step < 75 else 100.0
    grid = np.arange(0.0, u.max() + step / 2, step)
    j = np.clip(np.searchsorted(u, grid), 1, len(u) - 1)
    near = np.minimum(np.abs(u[j - 1] - grid), np.abs(u[j] - grid))
    miss = grid[near > step / 2]
    add = pd.DataFrame({c: "" for c in tr.columns}, index=range(len(miss)))
    add["video_ms"] = miss.astype(int)
    add["t_ns"] = (miss * 1e6).astype(np.int64)
    add["is_lead"] = 1
    add["level"] = 0
    out = pd.concat([tr.astype(object), add.astype(object)], ignore_index=True)
    out["_k"] = pd.to_numeric(out.video_ms, errors="coerce")
    return out.sort_values("_k", kind="stable").drop(columns="_k")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args(argv)
    n = 0
    for run in sorted(p for p in a.src.iterdir() if (p / "tracks.csv").is_file()):
        d = a.dst / run.name
        d.mkdir(parents=True, exist_ok=True)
        fill(pd.read_csv(run / "tracks.csv", dtype=str, keep_default_na=False)).to_csv(d / "tracks.csv", index=False)
        for f in ("run.json", "headless.json"):
            if (run / f).is_file():
                shutil.copy(run / f, d / f)
        n += 1
    print(f"filled {n} runs -> {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
