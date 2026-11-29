"""amendment 58 A: openpilot offline runner on the A73 test segments (group T minus 090054 / 094055 / 100056 / 122655), in parallel processes.

  python -m scripts.oprun.a73_batch --t-segments E:/week_runs/t_segments.txt --calib E:/week_runs/a58/calib_a73_t11.json \
      --video-dir E:/A73_raw/drive_20261004/raw/Movies/LaneTeach --out-dir E:/week_runs/a58/op_a73
Writes <out-dir>/<seg>.csv, <seg>_onsets.csv and run_summary.json (per-segment frames, onsets, wall s).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_MODEL = None


def _init(threads: int) -> None:
    global _MODEL
    from scripts.oprun import op_offline as o
    _MODEL = o.OpModel(threads=threads)


def _run_one(args: tuple) -> dict:
    seg, video, calib, out_dir, max_frames = args
    from scripts.oprun import op_offline as o
    t0 = time.time()
    e = o.euler_from_vp(float(calib["cx"]), float(calib["v0"]), o.A73_K)
    _MODEL.reset()
    _MODEL.hb = o.HardBrake()
    rows = o.run_frames(_MODEL, o.video_frames(Path(video), o.DT_MDL), o.A73_K, lambda t: e, max_frames)
    ons = o.write_run(Path(out_dir) / f"{seg}.csv", rows)
    t = np.array([r[0] for r in rows])
    return {"seg": seg, "frames": len(rows), "span_s": round(float(t[-1] - t[0]), 1) if len(t) else 0.0, "onsets": len(ons),
            "euler_deg": [round(float(np.degrees(x)), 3) for x in e], "wall_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    from scripts.oprun.a73_calib import test_segments
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--t-segments", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma list of segment ids")
    a = ap.parse_args(argv)
    calib = json.loads(a.calib.read_text(encoding="utf-8"))
    segs = test_segments(a.t_segments)
    if a.only:
        segs = [s for s in segs if s in a.only.split(",")]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(a.video_dir / f"LaneTeach_{s}.mp4"), calib[s], str(a.out_dir), a.max_frames) for s in segs]
    t0 = time.time()
    runs = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as ex:
        for r in ex.map(_run_one, jobs):
            runs.append(r)
            print(json.dumps(r), flush=True)
    summ = {"segments": len(runs), "frames": sum(r["frames"] for r in runs), "onsets": sum(r["onsets"] for r in runs),
            "total_wall_s": round(time.time() - t0, 1), "runs": runs}
    (a.out_dir / "run_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "runs"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
