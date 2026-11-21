"""amendment 17 (G2) offline: VRU TTC candidates V1 / V2 / V3 replayed on phone KITTI runs (tracks.csv), scored by kitti_replay_score.py.

Every row's level is recomputed with ONE function for the base and every candidate (v13_replay.level_of: ttc_gate on40 with the track
history since its first row, closing > 0.5 m/s, 2.7 / 1.5 s; no hysteresis) from the logged range_m / ttc_s. Non-VRU rows are identical in
every variant. VRU = pedestrian, rider, bicycle, motorcycle.
  base  level_of(range, ttc)
  V1    the VRU level counts only after the base level >= 1 on >= 3 consecutive rows of that track (persistence)
  V2    VRU ttc = range / (-slope), slope = least-squares slope of range_m over the last 1.0 s of the track (>= 5 rows), none if slope >= 0
  V3    VRU level 0 when the closing speed range / ttc < 1.5 m/s
Output: one phone-format run folder per (variant, run) with run_config lead = rep_<variant> (range / ttc unchanged), for
kitti_replay_score.py --base "range=v2m,ttc=ekf_h,lead=rep_base".

  python scripts/phone/vru_rules_replay.py --runs E:/adastest_data/runs/amend14_kitti/D15on40_/B --out D:/FA26AI71_pipe/as_runs/v17
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v13_replay import level_of  # noqa: E402

VRU = {"pedestrian", "rider", "bicycle", "motorcycle"}
PERSIST_N, SLOPE_WIN_S, SLOPE_MIN_N, VRU_MIN_CLOSING = 3, 1.0, 5, 1.5
VARIANTS = ("base", "V1", "V2", "V3")


def slope_ttc(t: np.ndarray, r: np.ndarray, i: int) -> float:
    m = (t >= t[i] - SLOPE_WIN_S) & (t <= t[i]) & np.isfinite(r)
    m[i + 1:] = False
    if m.sum() < SLOPE_MIN_N:
        return np.nan
    s = np.polyfit(t[m], r[m], 1)[0]
    return float(r[i] / -s) if s < 0 and np.isfinite(r[i]) else np.nan


def levels(tr: pd.DataFrame, variant: str) -> np.ndarray:
    out = np.zeros(len(tr), int)
    tr = tr.reset_index(drop=True)
    for _, g in tr.groupby("track_id", sort=False):
        g = g.sort_values("video_ms")
        t = g.video_ms.to_numpy() / 1000.0
        r = g.range_m.to_numpy(float)
        tt = g.ttc_s.to_numpy(float)
        vru = g.cls.iloc[0] in VRU
        run = 0
        for k, idx in enumerate(g.index):
            hist = t[k] - t[0]
            ttc = slope_ttc(t, r, k) if (vru and variant == "V2") else tt[k]
            lv = level_of(r[k], ttc, hist)
            if vru and variant == "V3" and lv >= 1 and r[k] / ttc < VRU_MIN_CLOSING:
                lv = 0
            if vru and variant == "V1":
                run = run + 1 if lv >= 1 else 0
                lv = lv if run >= PERSIST_N else 0
            out[idx] = lv
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    n = 0
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        tr = pd.read_csv(run / "tracks.csv")
        for v in VARIANTS:
            d = a.out / f"{v}_{run.name}"
            d.mkdir(parents=True, exist_ok=True)
            tr.assign(level=levels(tr, v)).to_csv(d / "tracks.csv", index=False)
            shutil.copy(run / "headless.json", d / "headless.json")
            rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
            rj.setdefault("settings", {}).setdefault("run_config", {})["lead"] = f"rep_{v}"
            (d / "run.json").write_text(json.dumps(rj), encoding="utf-8")
            n += 1
    print(json.dumps({"runs_written": n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
