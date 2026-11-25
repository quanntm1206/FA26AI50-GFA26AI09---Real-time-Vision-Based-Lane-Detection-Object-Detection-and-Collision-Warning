"""amendment 75 runtime: per-frame inference latency of every compared system's models on the SAME PC GPU (RTX 5060 Ti, WSL), run alone
(no other GPU job), on real A73 frames: 20 warm-up + 200 timed calls, p50 / p95 ms, file size MB. Neural models only (each system's
post-processing is reported separately for the Python ports: Lyne fusion per frame). Phone numbers are NOT derived from this (only measured:
amendment 74 for OURS, 58c for OP / FP).

  python scripts/ext75/bench_runtime.py --out /mnt/e/week_runs/a75/runtime.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
FRAME_VIDEO = "/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_20261004_084053.mp4"
N_WARM, N_TIMED = 20, 200


def frames(n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(FRAME_VIDEO)
    out = []
    cap.set(cv2.CAP_PROP_POS_MSEC, 120_000)
    while len(out) < n:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
        for _ in range(5):
            cap.grab()
    return out


def timeit(fn, imgs) -> dict:
    for i in range(N_WARM):
        fn(imgs[i % len(imgs)])
    ts = []
    for i in range(N_TIMED):
        t0 = time.perf_counter()
        fn(imgs[i % len(imgs)])
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}


def ort_session(path: str):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    imgs = frames(40)
    res = {}

    def ultra(name, w, imgsz, squash=None):
        m = YOLO(w)
        f = (lambda im: m.predict(cv2.resize(im, (squash, squash)), imgsz=imgsz, verbose=False)) if squash else \
            (lambda im: m.predict(im, imgsz=imgsz, verbose=False))
        res[name] = {**timeit(f, imgs), "size_mb": round(os.path.getsize(w) / 1e6, 1)}

    def onnx(name, path, feed):
        s = ort_session(path)
        res[name] = {**timeit(lambda im: s.run(None, feed(s, im)), imgs), "size_mb": round(os.path.getsize(path) / 1e6, 1),
                     "providers": s.get_providers()[:1]}

    jobs = [
        lambda: ultra("OURS D-d detector (YOLO11n, 960)", "/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/weights/best.pt", 960),
        lambda: onnx("OURS lane student UFLDv2 800x320 (fp32 ONNX)", "/mnt/d/FA26AI71_lane_student/export/ufldv2s800_student.onnx",
                     lambda s, im: {s.get_inputs()[0].name: np.random.rand(*[d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape]).astype(np.float32)}),
        lambda: ultra("VCA YOLOv10n COCO (640)", "/mnt/f/ext75/models/yolov10n.pt", 640),
        lambda: onnx("VCA lane UFLD v1 CULane 288x800", "/mnt/f/ext75/sdi_models/resource/model/ultra_fast_lane_detection_culane_288x800.onnx",
                     lambda s, im: {s.get_inputs()[0].name: np.random.rand(1, 3, 288, 800).astype(np.float32)}),
        lambda: ultra("LYNE YOLOv8n Indian roads (320, squashed)", "/mnt/f/ext75/Lyne-ADAS/models/weights/lyne-indian-yolov8n.pt", 320, squash=320),
        lambda: onnx("SDI YOLOX-nano 480x640", "/mnt/f/ext75/sdi_models/resource/model/yolox_nano_480x640.onnx",
                     lambda s, im: {s.get_inputs()[0].name: np.random.rand(1, 3, 480, 640).astype(np.float32)}),
        lambda: onnx("SDI LapDepth 256x512 (visualisation only)", "/mnt/f/ext75/sdi_models/resource/model/ldrn_kitti_resnext101_pretrained_data_grad_256x512.onnx",
                     lambda s, im: {s.get_inputs()[0].name: np.random.rand(1, 3, 256, 512).astype(np.float32)}),
    ]
    for path, name in (("/mnt/e/ext/openpilot/openpilot/selfdrive/modeld/models/driving_supercombo.onnx", "OP supercombo v0.11.2"),
                       ("/mnt/e/ext/flowpilot/selfdrive/assets/models/f2/supercombo.onnx", "FP supercombo f2")):
        def mk(p=path, n=name):
            s = ort_session(p)
            feed = {}
            for i in s.get_inputs():
                shp = [d if isinstance(d, int) else 1 for d in i.shape]
                dt = np.uint8 if "uint8" in i.type else np.float32
                feed[i.name] = (np.random.rand(*shp) * (255 if dt == np.uint8 else 1)).astype(dt)
            res[n] = {**timeit(lambda im: s.run(None, feed), imgs), "size_mb": round(os.path.getsize(p) / 1e6, 1), "providers": s.get_providers()[:1]}
        jobs.append(mk)
    for j in jobs:
        try:
            j()
        except Exception as e:                         # report, do not hide
            res[f"error_{len(res)}"] = repr(e)[:300]
    import lyne_port as lp
    eng = lp.LyneEngine(lp.Geom.from_intrinsics(1278.3, 1278.3, 1920, 1080, 480.0, 1.3))
    dets = [("CAR", lp.Box(0.45, 0.45, 0.55, 0.6), 0.9), ("MOTORCYCLE", lp.Box(0.3, 0.5, 0.35, 0.65), 0.8)]
    k = [0]

    def lyne_step(_im):
        k[0] += 1
        eng.update(dets, k[0] * 0.1, 10.0)
    res["LYNE fusion port (Python, per frame, CPU)"] = timeit(lyne_step, imgs)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
