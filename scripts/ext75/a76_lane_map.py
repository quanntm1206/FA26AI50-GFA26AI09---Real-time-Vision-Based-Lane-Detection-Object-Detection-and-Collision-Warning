"""amendment 76 (V2 lead swap): lane input for geo_hold_lanes_replay.py --a73-layout on the PC (OURS_PC) runs, from the phone lane results.

For every A73 segment: <out>/T_<seg>/lanes.csv = the phone run's lanes.csv (byte copy, 1920 x 1080 image coordinates, the same frame size as the
PC boxes) and <out>/T_<seg>/metrics.csv = one row per distinct PC frame video_ms v with lane_seq = the lane_seq of the LAST phone frame whose
video_ms <= v (the app's lane_source = last: the lane result the phone pipeline was using at that video time), empty before the first phone
frame. No lane is recomputed, nothing is interpolated.

  python scripts/ext75/a76_lane_map.py --phone-runs /mnt/e/week_runs/a73/runs_identity --pc-runs /mnt/f/a75_runs/OURS_PC/a73/in \
      --out /mnt/e/week_runs/a76/V2/lanes
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def lane_rows(pc_video_ms: np.ndarray, phone: pd.DataFrame) -> pd.DataFrame:
    """(t_ns, video_ms, lane_seq) per PC frame; lane_seq as string ('' when no phone frame at or before)."""
    ph = phone[["video_ms", "lane_seq"]].copy()
    ph["video_ms"] = pd.to_numeric(ph["video_ms"], errors="coerce")
    ph = ph.dropna(subset=["video_ms"]).sort_values("video_ms", kind="stable")
    pv = ph["video_ms"].to_numpy(float)
    ps = ph["lane_seq"].astype(str).to_numpy()
    j = np.searchsorted(pv, pc_video_ms, side="right") - 1
    seq = np.where(j >= 0, ps[np.clip(j, 0, None)], "")
    seq = np.where(np.isin(seq, ["nan", "None"]), "", seq)
    return pd.DataFrame({"t_ns": (pc_video_ms * 1e6).round().astype(np.int64), "video_ms": pc_video_ms.astype(np.int64), "lane_seq": seq})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--phone-runs", type=Path, required=True)
    ap.add_argument("--pc-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    summ = {}
    for pc in sorted(p for p in a.pc_runs.iterdir() if (p / "tracks.csv").is_file()):
        ph = a.phone_runs / pc.name
        if not (ph / "lanes.csv").is_file() or not (ph / "metrics.csv").is_file():
            summ[pc.name] = {"missing_phone_lanes": str(ph)}
            continue
        d = a.out / pc.name
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ph / "lanes.csv", d / "lanes.csv")
        vm = pd.to_numeric(pd.read_csv(pc / "tracks.csv", usecols=["video_ms"])["video_ms"], errors="coerce").dropna().unique()
        vm = np.sort(vm.astype(float))
        m = lane_rows(vm, pd.read_csv(ph / "metrics.csv", usecols=["video_ms", "lane_seq"], dtype=str, keep_default_na=False))
        m.to_csv(d / "metrics.csv", index=False)
        summ[pc.name] = {"pc_frames": int(len(vm)), "frames_with_lane_seq": int((m.lane_seq != "").sum())}
        print(json.dumps({"run": pc.name, **summ[pc.name]}), flush=True)
    (a.out / "lane_map_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
