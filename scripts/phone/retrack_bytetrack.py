"""amendment 28 (descriptive): re-track the phone's detections with Ultralytics BYTETracker and write phone-format run folders.

The phone tracks.csv rows with predicted == 0 are every detection of their frame (SimpleTracker returns the detector box of every matched
or new track), so re-tracking them isolates the tracker: the boxes, classes, confidences, is_lead, range_m and v2m_m stay as logged, only
track_id changes. Detections that BYTETracker does not output on a frame (unconfirmed / low score) get a fresh id each (they never reach
the EKF min_age). Then replay the app's EKF-h + hysteresis + on40 with warn_rules_replay.py (base) and score as usual.

  <WSL venv python> scripts/phone/retrack_bytetrack.py --runs /mnt/e/adastest_data/runs/amend16_kitti/G1def_/B --out /mnt/e/week_runs/bt/def
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def retrack(tr: pd.DataFrame, fps: float = 10.0, kalman_box: bool = False) -> pd.DataFrame:
    """kalman_box: write BYTETracker's output box (its Kalman state after the update, what Ultralytics model.track() returns and
    pc_ttc_kitti.py logs) instead of the raw detection box, for the rows the tracker outputs."""
    from ultralytics.cfg import get_cfg
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import ROOT
    cfg = get_cfg(ROOT / "cfg/trackers/bytetrack.yaml")
    trk = BYTETracker(cfg)  # 8.4.171: frame rate is not a constructor argument (track_buffer of bytetrack.yaml in frames)
    classes = sorted(tr.cls.astype(str).unique())
    cidx = {c: i for i, c in enumerate(classes)}
    tr = tr.reset_index(drop=True).copy()
    det = tr[tr.get("predicted", 0) == 0]
    new_id = np.full(len(tr), -1, dtype=np.int64)
    fresh = 1_000_000
    for vm in sorted(det.video_ms.unique()):
        rows = det.index[det.video_ms == vm].to_numpy()
        g = tr.loc[rows]
        arr = np.column_stack([g.x1, g.y1, g.x2, g.y2, g.conf.astype(float), g.cls.astype(str).map(cidx)]).astype(np.float32)
        out = trk.update(Boxes(arr, (2000, 4000)), None)
        assigned = set()
        for o in np.asarray(out).reshape(-1, out.shape[-1] if len(out) else 8):
            idx = int(o[-1])
            if 0 <= idx < len(rows):
                new_id[rows[idx]] = int(o[4])
                assigned.add(idx)
                if kalman_box:
                    tr.loc[rows[idx], ["x1", "y1", "x2", "y2"]] = [float(o[0]), float(o[1]), float(o[2]), float(o[3])]
        for k, r in enumerate(rows):
            if k not in assigned:
                new_id[r] = fresh
                fresh += 1
    tr["track_id"] = new_id
    return tr[tr.track_id >= 0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kalman-box", action="store_true")
    a = ap.parse_args(argv)
    n = 0
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file() and "attempt" not in p.name):
        tr = retrack(pd.read_csv(run / "tracks.csv"), kalman_box=a.kalman_box)
        d = a.out / run.name
        d.mkdir(parents=True, exist_ok=True)
        tr.to_csv(d / "tracks.csv", index=False)
        for f in ("headless.json", "run.json"):
            if (run / f).is_file():
                shutil.copy(run / f, d / f)
        print(json.dumps({"run": run.name, "rows": len(tr), "tracks": int(tr.track_id.nunique())}), flush=True)
        n += 1
    print(json.dumps({"runs_written": n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
