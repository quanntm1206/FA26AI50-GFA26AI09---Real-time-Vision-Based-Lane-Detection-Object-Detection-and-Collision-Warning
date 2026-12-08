"""v12 part A step 5: cache detector (YOLOv8s D1, BDD100K classes) and lane (CLRNet-R18, CULane) outputs for every on-disk
CAM_FRONT keyframe AND sweep of the chosen scenes. Pure inference caching: no distance/TTC method, no GT comparison.

  python scripts/101_v12_nusc_cache.py --slim outputs/<utc>_v12_nusc_gt/slim_meta.json --splits val train [--max-images N]

Output: outputs/<utc>_v12_nusc_cache/{det.csv, lanes.jsonl, images.csv, summary.json} (resumable: --out of a previous run).
Models (paths overridable by env / args, sha256 recorded):  NUSC_YOLO_ONNX, NUSC_CLRNET_ONNX, NUSC_LANE_RUNTIME (lane_runtime.py of the
Khang/Triet handoff: numpy+onnxruntime port of CLRNet CULane pre/post-processing, read-only import)."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def add_nvidia_dll_dirs():
    """Windows: pip nvidia-*-cu13 wheels keep their DLLs in nvidia/<pkg>/bin[/x86_64]; without this ORT's CUDA EP silently falls back
    to CPU (same fix as ADAS_Pipeline_v1/src/adas/lane.py::_add_nvidia_dll_dirs)."""
    import site

    if not hasattr(os, "add_dll_directory"):
        return
    for sp in site.getsitepackages():
        for d in Path(sp, "nvidia").glob("*/bin*"):
            for b in (d, *d.glob("x86_64")):
                if b.is_dir() and any(b.glob("*.dll")):
                    os.add_dll_directory(str(b))
                    os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


add_nvidia_dll_dirs()

REPO = Path(__file__).resolve().parents[1]
DO_AN = REPO.parent  # .../Do_an (sibling folders hold data and models)
YOLO_ONNX = os.environ.get(
    "NUSC_YOLO_ONNX", str(DO_AN.parents[1] / "adas" / "Pipeline-material" / "models" / "object" / "d1_rfs_960.onnx")
)
CLRNET_ONNX = os.environ.get(
    "NUSC_CLRNET_ONNX",
    str(
        DO_AN / "07_KHANG_PIPELINE_HANDOFF" / "models" / "lane_onnx" / "clrnet-r18.onnx"
    ),
)
LANE_RUNTIME = os.environ.get(
    "NUSC_LANE_RUNTIME",
    str(
        DO_AN
        / "07_KHANG_PIPELINE_HANDOFF"
        / "repo"
        / "Phân chia"
        / "Integration_Triet_Khang"
        / "runtime"
        / "lane_runtime.py"
    ),
)
NUSC_ROOT = os.environ.get("NUSC_ROOT", str(DO_AN / "data" / "nuScenes"))
YOLO_IMGSZ = 960  # static export size
YOLO_CONF = 0.10  # B5: cache threshold; downstream thresholds (>= this) are a pure filter of det.csv
YOLO_IOU = 0.7  # ultralytics default NMS IoU
PREFETCH = 4  # B5: decode threads
# BDD100K class -> KITTI-like class (same as dtt.tracking_io.DEFAULT_YOLO_CLASS_MAP; traffic light/sign are not road users)
BDD_TO_KITTI = {
    "pedestrian": "Pedestrian",
    "rider": "Cyclist",
    "bicycle": "Cyclist",
    "motorcycle": "Cyclist",
    "car": "Car",
    "truck": "Truck",
    "bus": "Truck",
    "train": "Tram",
}


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_lane_runtime(path):
    spec = importlib.util.spec_from_file_location("lane_runtime_ro", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def image_list(slim, root, splits_by_scene):
    rows = []
    for sc, spl in splits_by_scene.items():
        for st in slim["scenes"][sc]["samples"]:
            tok = slim["samples"][st]["cam_sd"]
            rows.append(
                (tok, slim["sd"][tok]["file"], "key", sc, spl, slim["sd"][tok]["ts"])
            )
        for tok in slim["sweeps"][sc]:
            rows.append(
                (tok, slim["sd"][tok]["file"], "sweep", sc, spl, slim["sd"][tok]["ts"])
            )
    return [r for r in rows if (Path(root) / r[1]).exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument(
        "--splits-file",
        default=str(REPO / "protocols" / "v12_nusc_splits_official.json"),
    )
    ap.add_argument("--root", default=NUSC_ROOT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument(
        "--mem-limit-gb",
        type=float,
        default=5.0,
        help="VRAM guard: abort if this process' GPU memory exceeds it",
    )
    a = ap.parse_args()
    slim = json.loads(Path(a.slim).read_text(encoding="utf-8"))
    sp = json.loads(Path(a.splits_file).read_text(encoding="utf-8"))
    split_of = {n: s for s in a.splits for n in sp[s] if n in slim["scenes"]}
    items = image_list(slim, a.root, split_of)
    if a.max_images:
        items = items[: a.max_images]
    out = (
        Path(a.out)
        if a.out
        else REPO
        / "outputs"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_v12_nusc_cache")
    )
    out.mkdir(parents=True, exist_ok=True)

    yolo_sha, clr_sha = sha256(YOLO_ONNX), sha256(CLRNET_ONNX)
    meta_json = json.loads(Path(YOLO_ONNX + ".json").read_text(encoding="utf-8"))
    assert meta_json["onnx_sha256"] == yolo_sha, (
        "YOLO ONNX sha256 differs from its export record"
    )
    names = {int(k): v for k, v in meta_json["names"].items()}

    import onnxruntime as ort
    from ultralytics import YOLO

    ort.preload_dlls()

    lr = load_lane_runtime(LANE_RUNTIME)
    yolo = YOLO(YOLO_ONNX, task="detect")
    lane = lr.ClrnetLane(Path(CLRNET_ONNX), clr_sha)

    done = set()
    img_csv = out / "images.csv"
    if img_csv.exists():
        with open(img_csv, newline="") as f:
            done = {r["sd_token"] for r in csv.DictReader(f)}
    todo = [r for r in items if r[0] not in done]
    print(f"{len(items)} images, {len(done)} done, {len(todo)} todo", flush=True)
    new_files = not img_csv.exists()
    fi, fd, fl = (
        open(img_csv, "a", newline=""),
        open(out / "det.csv", "a", newline=""),
        open(out / "lanes.jsonl", "a", encoding="utf-8"),
    )
    wi, wd = csv.writer(fi), csv.writer(fd)
    if new_files:
        wi.writerow(
            [
                "sd_token",
                "file",
                "kind",
                "scene",
                "split",
                "timestamp",
                "img_w",
                "img_h",
                "n_det",
                "n_lanes",
                "t_yolo_ms",
                "t_lane_ms",
            ]
        )
        wd.writerow(["sd_token", "cls_id", "cls", "conf", "x1", "y1", "x2", "y2"])

    def rd(r):
        return cv2.imread(str(Path(a.root) / r[1]), cv2.IMREAD_COLOR)

    t0 = time.time()
    with ThreadPoolExecutor(PREFETCH) as ex:
        futs = [ex.submit(rd, r) for r in todo[: PREFETCH * 2]]
        for i, r in enumerate(todo):
            img = futs[i].result()
            futs[i] = None
            if i + PREFETCH * 2 < len(todo):
                futs.append(ex.submit(rd, todo[i + PREFETCH * 2]))
            else:
                futs.append(None)
            if img is None:
                raise RuntimeError(f"unreadable image {r[1]}")
            h, w = img.shape[:2]
            ta = time.perf_counter()
            res = yolo.predict(
                img,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                iou=YOLO_IOU,
                device=0,
                half=False,
                verbose=False,
            )[0]
            tb = time.perf_counter()
            lanes, scores, _tm, crop_top = lane.infer_lanes(img)
            tc = time.perf_counter()
            b = res.boxes
            nd = 0 if b is None else len(b)
            if nd:
                for xyxy, c, k in zip(
                    b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
                ):
                    wd.writerow(
                        [
                            r[0],
                            int(k),
                            names[int(k)],
                            f"{float(c):.4f}",
                            *[f"{float(v):.2f}" for v in xyxy],
                        ]
                    )
            sides = lr.assign_ego_sides(lanes, w)
            fl.write(
                json.dumps(
                    dict(
                        sd_token=r[0],
                        crop_top=crop_top,
                        lanes=[
                            dict(
                                side=s,
                                score=None if c is None else round(float(c), 4),
                                pts=np.round(np.asarray(p, float), 1).tolist(),
                            )
                            for p, s, c in zip(lanes, sides, scores)
                        ],
                    )
                )
                + "\n"
            )
            wi.writerow(
                [
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    w,
                    h,
                    nd,
                    len(lanes),
                    f"{(tb - ta) * 1e3:.1f}",
                    f"{(tc - tb) * 1e3:.1f}",
                ]
            )
            if i % 500 == 0:
                for f_ in (fi, fd, fl):
                    f_.flush()
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    for f_ in (fi, fd, fl):
        f_.close()
    import pandas as pd

    im = pd.read_csv(img_csv)
    summ = dict(
        n_images=int(len(im)),
        by_kind_split={
            f"{k[0]}/{k[1]}": int(v)
            for k, v in im.groupby(["split", "kind"]).size().items()
        },
        yolo=dict(
            onnx=YOLO_ONNX,
            sha256=yolo_sha,
            imgsz=YOLO_IMGSZ,
            conf=YOLO_CONF,
            iou=YOLO_IOU,
            classes=names,
            bdd_to_kitti=BDD_TO_KITTI,
            provider="ultralytics onnxruntime (device 0)",
            dets_per_image_mean=float(im.n_det.mean()),
        ),
        lane=dict(
            onnx=CLRNET_ONNX,
            sha256=clr_sha,
            runtime=LANE_RUNTIME,
            runtime_sha256=sha256(LANE_RUNTIME),
            provider=lane.provider,
            frac_images_with_lanes=float((im.n_lanes > 0).mean()),
            lanes_per_image_mean=float(im.n_lanes.mean()),
        ),
        latency_ms=dict(
            yolo_median=float(im.t_yolo_ms.median()),
            lane_median=float(im.t_lane_ms.median()),
        ),
        gpu_seconds=round(time.time() - t0, 1),
        sha256=dict(
            det=sha256(out / "det.csv"),
            lanes=sha256(out / "lanes.jsonl"),
            images=sha256(img_csv),
        ),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print("OUT", out)


if __name__ == "__main__":
    main()
