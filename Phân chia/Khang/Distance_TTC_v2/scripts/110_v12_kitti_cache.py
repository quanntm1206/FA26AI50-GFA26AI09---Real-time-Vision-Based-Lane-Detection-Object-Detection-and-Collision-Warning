"""v12 part B: cache D1 (YOLOv8s ONNX) detections and CLRNet-R18 lanes of KITTI images. Caching only - nothing is scored here.

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/110_v12_kitti_cache.py --set object --what det     # Object train + val images (val is cached, never used for selection)
  $PY scripts/110_v12_kitti_cache.py --set object --what lane
  $PY scripts/110_v12_kitti_cache.py --set tracking --what det   # Tracking DEV + EVAL sequences (cfg v8.kf.dev_sequences / eval_sequences)
  $PY scripts/110_v12_kitti_cache.py --set tracking --what lane
Output: outputs/_cache_v12/<set>_<what>.{csv|jsonl} + <set>_<what>_meta.json (model sha256, counts, class mapping)."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, path_of
from dtt.v12 import models_io as MIO

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"


def frames_of(cfg, which):
    """list of (key, image path). key = 'frame' (Object) or 'seq/frame' (Tracking)."""
    if which == "object":
        base = path_of(cfg, "kitti_object_v11") / "image_2"
        ids = []
        for s in ("train", "val"):
            ids += (
                (PROJECT_DIR / "protocols" / "split_3dop" / f"{s}.txt")
                .read_text()
                .split()
            )
        return [(i, base / f"{i}.png") for i in ids]
    trk = path_of(cfg, "kitti_tracking")
    kf = cfg["v8"]["kf"]
    out = []
    for s in kf["dev_sequences"] + kf["eval_sequences"]:
        out += [
            (f"{s}/{int(p.stem)}", p)
            for p in sorted((trk / "image_02" / s).glob("*.png"))
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["object", "tracking"], required=True)
    ap.add_argument("--what", choices=["det", "lane"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    items = frames_of(cfg, a.set)
    if a.limit:
        items = items[: a.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    stem = CACHE / f"{a.set}_{a.what}"
    t0 = time.time()
    if a.what == "det":
        det = MIO.D1Detector()
        rows = []
        for n, (k, p) in enumerate(items):
            img = cv2.imread(str(p))
            for i, d in enumerate(det.detect(img)):
                rows.append(
                    dict(
                        key=k,
                        det_idx=i,
                        x1=d["box"][0],
                        y1=d["box"][1],
                        x2=d["box"][2],
                        y2=d["box"][3],
                        cls=d["cls"],
                        det_cls=d["det_cls"],
                        conf=d["conf"],
                    )
                )
            if n % 500 == 0:
                print(n, len(items), round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
        meta = dict(
            model=str(det.path),
            model_sha256=MIO.sha256(det.path),
            imgsz=MIO.D1_IMGSZ,
            conf=MIO.D1_CONF,
            class_map=MIO.D1_TO_PRIOR,
        )
    else:
        net = MIO.LaneNet()
        with open(stem.with_suffix(".jsonl"), "w") as f:
            for n, (k, p) in enumerate(items):
                lanes = net.lanes(cv2.imread(str(p)))
                f.write(
                    json.dumps(
                        dict(key=k, lanes=[np.round(l, 1).tolist() for l in lanes])
                    )
                    + "\n"
                )
                if n % 500 == 0:
                    print(n, len(items), round(time.time() - t0), flush=True)
        meta = dict(
            model=str(net.path),
            model_sha256=MIO.sha256(net.path),
            quan_repo=str(MIO.quan_repo()),
            providers=net.sess.get_providers(),
        )
    meta.update(
        n_images=len(items), seconds=round(time.time() - t0, 1), what=a.what, set=a.set
    )
    Path(str(stem) + "_meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8"
    )
    print("done", stem, meta)


if __name__ == "__main__":
    main()
