"""amendment 32 M3: 1-Euro box smoothing BEFORE the TTC filter, replayed on phone runs (tracks.csv).

Per track_id, the app's BoxSmoother (mirrored by box_flicker.BoxSmootherMirror: 1-Euro on centre x / y, width, height; minCutoff 1.0 Hz,
beta 0.007, dCutoff 1.0 Hz of amendment 4 B1, today used for the HUD only) is applied to the detector rows (predicted 0) in video_ms
order; the smoothed box replaces x1..y2. The output run folders are replayed with warn_rules_replay.py (app EKF / level / on40 mirror).

  python scripts/phone/smooth_replay.py --runs <dir of run folders> --out <dir> [--min-cutoff 1.0 --beta 0.007 --d-cutoff 1.0]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_flicker import BETA, D_CUTOFF_HZ, MIN_CUTOFF_HZ, BoxSmootherMirror  # noqa: E402


def smooth(tr: pd.DataFrame, min_cutoff: float = MIN_CUTOFF_HZ, beta: float = BETA, d_cutoff: float = D_CUTOFF_HZ) -> pd.DataFrame:
    tr = tr.reset_index(drop=True).copy()
    sm = BoxSmootherMirror(min_cutoff, beta, d_cutoff)
    det = tr[tr.get("predicted", 0) == 0] if "predicted" in tr else tr
    for vm in sorted(det.video_ms.unique()):
        rows = det.index[det.video_ms == vm].to_numpy()
        g = tr.loc[rows]
        boxes = [(int(t), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                 for t, x1, y1, x2, y2 in zip(g.track_id, g.x1, g.y1, g.x2, g.y2)]
        out = sm.update(boxes, vm / 1000.0)
        for r, o in zip(rows, out[:len(rows)]):   # Shown dataclass: tid, cx, cy, w, h, ...
            tr.loc[r, ["x1", "y1", "x2", "y2"]] = [o.cx - o.w / 2, o.cy - o.h / 2, o.cx + o.w / 2, o.cy + o.h / 2]
    return tr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-cutoff", type=float, default=MIN_CUTOFF_HZ)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--d-cutoff", type=float, default=D_CUTOFF_HZ)
    a = ap.parse_args(argv)
    n = 0
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file() and "attempt" not in p.name):
        d = a.out / run.name
        d.mkdir(parents=True, exist_ok=True)
        smooth(pd.read_csv(run / "tracks.csv"), a.min_cutoff, a.beta, a.d_cutoff).to_csv(d / "tracks.csv", index=False)
        for f in ("headless.json", "run.json"):
            if (run / f).is_file():
                shutil.copy(run / f, d / f)
        n += 1
    print(json.dumps({"runs_written": n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
