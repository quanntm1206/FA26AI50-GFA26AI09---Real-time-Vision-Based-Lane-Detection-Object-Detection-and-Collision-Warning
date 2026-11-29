"""amendment 14 step 2: ADAS_Pipeline_v1 v13 KITTI rows (scripts/32_run_methods_kitti.py) -> phone run folders, so that
scripts/phone/kitti_replay_score.py scores the PC pipeline and the phone with the same matcher, GT and metrics.

Input: <methods dir>/<range>_<ttc>/rows_<seq>.csv (frame, track_id, det_cls, conf, x1..y2, z_m, ttc_s, ttc_rate, level, in_path,
lateral_m). Output per config and sequence: <out>/<range>_<ttc>_<seq>/ with
  tracks.csv     video_ms = frame * 1000 / fps, track_id, cls, conf, x1..y2, range_m = z_m, ttc_s, level, is_lead;
  headless.json  {"video": "kitti_<seq>.mp4"}      (kitti_replay_score.seq_and_stride reads the sequence from it);
  run.json       {"settings": {"run_config": {"range": "pc_<range>", "ttc": "pc_<ttc>", "lead": "pc"}}}.
Lead (is_lead = 1): per frame the in_path object with the smallest z_m (the pipeline's corridor, nearest in-path object = the
phone's lead definition); no in_path object -> no lead. Rows without z_m keep range_m empty.

  python scripts/eval/v13_rows_to_tracks.py --methods D:/FA26AI71_pipe/outputs/<utc>_v13_methods --out D:/FA26AI71_pipe/as_runs/<tag>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "ttc_s", "level", "is_lead"]


def to_tracks(rows: pd.DataFrame, fps: float = 10.0) -> pd.DataFrame:
    r = rows.copy()
    r["video_ms"] = np.rint(r.frame * 1000.0 / fps).astype(int)
    r["cls"] = r.det_cls
    r["range_m"] = r.z_m
    inp = r.in_path.astype(str).str.lower().isin(["true", "1"]) & r.z_m.notna()
    r["is_lead"] = 0
    lead_idx = r[inp].groupby("frame").z_m.idxmin()
    r.loc[lead_idx.to_numpy(), "is_lead"] = 1
    r["level"] = r.level.fillna(0).astype(int)
    return r[COLS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", type=Path, required=True, help="<utc>_v13_methods dir (or a parent holding several)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args(argv)
    n = 0
    for cfg_dir in sorted(p for p in a.methods.rglob("*_*") if p.is_dir() and any(p.glob("rows_*.csv"))):
        rg, tt = cfg_dir.name.split("_", 1)
        for f in sorted(cfg_dir.glob("rows_*.csv")):
            seq = f.stem.split("_", 1)[1]
            d = a.out / f"{rg}_{tt}_{seq}"
            d.mkdir(parents=True, exist_ok=True)
            to_tracks(pd.read_csv(f), a.fps).to_csv(d / "tracks.csv", index=False)
            (d / "headless.json").write_text(json.dumps({"video": f"kitti_{seq}.mp4"}), encoding="utf-8")
            (d / "run.json").write_text(json.dumps({"settings": {"run_config": {"range": f"pc_{rg}", "ttc": f"pc_{tt}", "lead": "pc"},
                                                                 "source": str(f)}}), encoding="utf-8")
            n += 1
    print(json.dumps({"runs_written": n, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
