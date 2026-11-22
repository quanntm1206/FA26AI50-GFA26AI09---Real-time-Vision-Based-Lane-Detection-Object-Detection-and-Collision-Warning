"""amendment 29: golden fixture for the Kotlin ByteTrackLite parity test.

For each phone KITTI run given, the detections of every frame (tracks.csv rows with predicted 0, in row order) are fed to Ultralytics
8.4.171 BYTETracker (bytetrack.yaml defaults), exactly as scripts/phone/retrack_bytetrack.py does; the fixture stores per frame the
detections [x1, y1, x2, y2, conf, cls_index] and the id BYTETracker outputs for each detection (-1 = not output on that frame).

  <WSL venv python> scripts/phone/make_bytetrack_golden.py --runs <run> <run> ... \
      --out apps/android/app/src/testProto/resources/bytetrack_golden.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def frames_of(tr: pd.DataFrame, classes: list[str]) -> list[dict]:
    from ultralytics.cfg import get_cfg
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import ROOT
    trk = BYTETracker(get_cfg(ROOT / "cfg/trackers/bytetrack.yaml"))
    cidx = {c: i for i, c in enumerate(classes)}
    det = tr[tr.get("predicted", 0) == 0]
    out = []
    for vm in sorted(det.video_ms.unique()):
        g = det[det.video_ms == vm]
        arr = np.column_stack([g.x1, g.y1, g.x2, g.y2, g.conf.astype(float), g.cls.astype(str).map(cidx)]).astype(np.float32)
        res = np.asarray(trk.update(Boxes(arr, (2000, 4000)), None))
        ids = [-1] * len(g)
        kbox: list = [None] * len(g)   # BYTETracker output box (Kalman state after the update) of the rows it outputs (tracker=bt_k)
        for o in res.reshape(-1, res.shape[-1] if res.size else 8):
            ids[int(o[-1])] = int(o[4])
            kbox[int(o[-1])] = [round(float(v), 4) for v in o[:4]]
        out.append({"video_ms": int(vm), "dets": [[round(float(v), 4) for v in row] for row in arr.tolist()], "ids": ids,
                    "kbox": kbox})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    seqs = []
    for run in a.runs:
        tr = pd.read_csv(run / "tracks.csv")
        classes = sorted(tr.cls.astype(str).unique())
        seqs.append({"run": run.name, "classes": classes, "frames": frames_of(tr, classes)})
    import ultralytics
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import ROOT
    cfg = get_cfg(ROOT / "cfg/trackers/bytetrack.yaml")
    params = {k: getattr(cfg, k) for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh",
                                           "fuse_score")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"ultralytics": ultralytics.__version__, "params": params, "sequences": seqs}), encoding="utf-8")
    print(json.dumps({"sequences": len(seqs), "frames": sum(len(s["frames"]) for s in seqs),
                      "rows": sum(len(f["ids"]) for s in seqs for f in s["frames"]), "bytes": a.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
