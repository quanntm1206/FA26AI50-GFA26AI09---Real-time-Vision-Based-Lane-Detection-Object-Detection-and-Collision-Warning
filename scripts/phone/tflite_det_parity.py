"""amendment 29 (1), descriptive: the phone's TFLite detector on PC with the app's pre / post processing, on the phone's replay clips.

App path reproduced (TfliteYoloDetector.kt + YoloDecode.kt):
  - frame: H.264 replay clip decoded by OpenCV (BGR -> RGB); the phone decodes the same clip with MediaCodec and converts YUV -> ARGB
    (YuvToArgb), which is NOT reproduced here (OpenCV's own YUV -> BGR);
  - letterbox to the model input (HxW from the model), scale = min(W/w, H/h), new size = int(w*scale) x int(h*scale), bilinear resize
    (--resize cv2 = cv2.INTER_LINEAR; the app's default Android createScaledBitmap(filter=true) is also bilinear), pad 114 centred
    (pad = (dst - new) / 2, floor of the left / top), float32 RGB / 255, NHWC;
  - output [1, 4 + nc, anchors]: cx, cy, w, h normalised by the input size, scaled back; best class score >= conf (0.30); per-class
    NMS with IoU >= 0.50 suppressing (greedy by score); boxes un-letterboxed to frame pixels.
The interpreter runs on CPU (XNNPACK): the fp16 weights are computed in fp32, unlike the phone GPU delegate (fp16 math).
Output: one CSV per clip with every detection (video_ms, x1, y1, x2, y2, conf, cls).

  ~/litert_venv/bin/python scripts/phone/tflite_det_parity.py --model apps/android/app/src/proto/assets/models/yolo11n_e5_544x960_fp16_dd.tflite \
      --manifest apps/android/app/src/proto/assets/models/phone_models_manifest.json --clips /mnt/e/adastest_data/kitti_replay \
      --seqs 0000,0001 --out /mnt/e/week_runs/tfl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def letterbox(rgb: np.ndarray, in_h: int, in_w: int) -> tuple[np.ndarray, float, float, float]:
    h, w = rgb.shape[:2]
    scale = min(in_w / w, in_h / h)
    nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
    pad_x, pad_y = (in_w - nw) / 2.0, (in_h - nh) / 2.0
    out = np.full((in_h, in_w, 3), 114, np.uint8)
    rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ox, oy = int(pad_x), int(pad_y)
    out[oy:oy + nh, ox:ox + nw] = rs
    return out.astype(np.float32) / 255.0, scale, pad_x, pad_y


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def decode(out: np.ndarray, nc: int, in_w: int, in_h: int, scale: float, pad_x: float, pad_y: float, conf: float, nms: float,
           normalised: bool = True):
    o = out.reshape(4 + nc, -1)
    sx, sy = (in_w, in_h) if normalised else (1.0, 1.0)   # TFLite boxes are normalised, Ultralytics ONNX boxes are in input pixels
    cx, cy, bw, bh = o[0] * sx, o[1] * sy, o[2] * sx, o[3] * sy
    sc = o[4:]
    cls = sc.argmax(0)
    best = sc.max(0)
    keep = best >= conf
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)[keep]
    boxes = (boxes - [pad_x, pad_y, pad_x, pad_y]) / scale
    best, cls = best[keep], cls[keep]
    res = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-best[idx], kind="stable")]
        kept = []
        for i in idx:
            if not kept or (iou(boxes[i], boxes[kept]) < nms).all():
                kept.append(i)
        res += [(*boxes[i], best[i], int(c)) for i in kept]
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--nms", type=float, default=0.50)
    a = ap.parse_args(argv)
    names = json.loads(Path(a.manifest).read_text(encoding="utf-8"))["class_names"]
    onnx = a.model.endswith(".onnx")   # fp32 ONNX export of the same weights (NCHW input, pixel boxes): isolates fp16 / export
    if onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        _, _, in_h, in_w = sess.get_inputs()[0].shape
        def run(x):
            return sess.run(None, {in_name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0]
    else:
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=a.model, num_threads=8)
        it.allocate_tensors()
        inp, outd = it.get_input_details()[0], it.get_output_details()[0]
        _, in_h, in_w, _ = inp["shape"]
        def run(x):
            it.set_tensor(inp["index"], x[None])
            it.invoke()
            return it.get_tensor(outd["index"])
    a.out.mkdir(parents=True, exist_ok=True)
    for seq in a.seqs.split(","):
        cap = cv2.VideoCapture(str(a.clips / f"kitti_{seq}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        rows, i = [], 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            x, scale, px, py = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), in_h, in_w)
            vm = int(round(i * 1000 / fps))
            rows += [(vm, *r[:5], names[r[5]]) for r in decode(run(x), len(names), in_w, in_h, scale, px, py, a.conf, a.nms,
                                                                normalised=not onnx)]
            i += 1
        with open(a.out / f"det_{seq}.csv", "w", encoding="utf-8") as f:
            f.write("video_ms,x1,y1,x2,y2,conf,cls\n")
            for r in rows:
                f.write("%d,%.3f,%.3f,%.3f,%.3f,%.5f,%s\n" % r)
        print(json.dumps({"seq": seq, "frames": i, "dets": len(rows)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
