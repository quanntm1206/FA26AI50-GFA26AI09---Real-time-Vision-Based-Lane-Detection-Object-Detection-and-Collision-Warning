"""v12 T3: cache the KLT box-scale cue of every D1 track of KITTI Tracking DEV + EVAL sequences (caching only, nothing is scored here).

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/112_v12_klt_cache.py [--seqs 0000 0001 ...] [--gaps 1 2]
For every track row at frame t and every gap k with a row of the SAME track at t-k: dtt.v12.klt_scale.klt_scale on the gray frames (t-k, t)
with the box of frame t-k. Output outputs/_cache_v12/tracking_klt.csv: seq, frame, id, k, logtau (= -ln scale), sd, n_pts, n_inl, n_klt, ms.
Tracks = the pipeline's D1 + ByteTrack cache (the one scripts/75 / 80 / 95 use). One process per sequence, OpenCV on 1 thread."""

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, root
from dtt.v12 import klt_scale as KS

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"


def _v8():
    spec = importlib.util.spec_from_file_location(
        "v8kf", PROJECT_DIR / "scripts" / "75_ttc_kf.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one_seq(args):
    seq, gaps = args
    cv2.setNumThreads(1)
    v8 = _v8()
    d = pd.read_csv(next((root() / v8.CACHE).glob(f"yolo_tracks_{seq}_*.csv")))
    img_dir = root() / v8.TRACKING / "image_02" / seq
    rows, gray = [], {}

    def g(f):
        if f not in gray:
            gray[f] = cv2.cvtColor(
                cv2.imread(str(img_dir / f"{f:06d}.png")), cv2.COLOR_BGR2GRAY
            )
            for old in [k for k in gray if k < f - max(gaps) - 1]:
                del gray[old]
        return gray[f]

    box = {
        (int(r.frame), int(r.yolo_id)): (r.x1, r.y1, r.x2, r.y2) for r in d.itertuples()
    }
    for f in sorted(d.frame.unique()):
        for r in d[d.frame == f].itertuples():
            for k in gaps:
                b0 = box.get((int(f) - k, int(r.yolo_id)))
                if b0 is None:
                    continue
                g0, g1 = g(int(f) - k), g(int(f))  # decode outside the timed region
                t0 = time.perf_counter()
                o = KS.klt_scale(g0, g1, b0)
                ms = (time.perf_counter() - t0) * 1e3
                rows.append(
                    dict(
                        seq=seq,
                        frame=int(f),
                        id=int(r.yolo_id),
                        k=k,
                        logtau=KS.logtau_of(o) if o["ok"] else np.nan,
                        sd=o["sd"],
                        n_pts=o["n_pts"],
                        n_inl=o["n_inl"],
                        n_klt=o["n_klt"],
                        ms=ms,
                    )
                )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--gaps", nargs="*", type=int, default=[1, 2])
    a = ap.parse_args()
    cfg = load_config()
    kf = cfg["v8"]["kf"]
    seqs = a.seqs or (kf["dev_sequences"] + kf["eval_sequences"])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(12, len(seqs))) as ex:
        res = list(ex.map(one_seq, [(s, a.gaps) for s in seqs]))
    df = pd.DataFrame([r for rs in res for r in rs])
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "tracking_klt.csv"
    df.to_csv(out, index=False)
    ok = df.logtau.notna()
    print(
        "rows",
        len(df),
        "ok",
        int(ok.sum()),
        "median ms/object",
        float(df.ms.median()),
        "mean ms",
        float(df.ms.mean()),
        "p95 ms",
        float(df.ms.quantile(0.95)),
        "wall_s",
        round(time.time() - t0, 1),
    )


if __name__ == "__main__":
    main()
