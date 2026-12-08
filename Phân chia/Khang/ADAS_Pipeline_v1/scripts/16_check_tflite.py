"""E4 GPU trial gate: does the onnx2tf TFLite detector give the same detections as its ONNX source?

  <tf-venv>/python scripts/16_check_tflite.py --onnx d1_960x544.onnx --tflite d1_960x544_float16.tflite [--n 50]

Runs both on the first --n BDD val images with the phone's preprocessing (letterbox HxW, RGB/255; NCHW for ONNX,
NHWC for TFLite), then the app's post-processing (best class, conf 0.25, class-aware NMS IoU 0.7). Gate (plan E4):
every ONNX detection has a TFLite detection of the same class with IoU >= 0.98 in >= 0.98 of the cases, and the
other way round. Needs tensorflow + onnxruntime (a separate venv; no torch).
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

CONF, NMS_IOU, GATE = 0.25, 0.7, 0.98


def letterbox(bgr, h, w):
    ih, iw = bgr.shape[:2]
    r = min(h / ih, w / iw)
    nw, nh = round(iw * r), round(ih * r)
    x = np.full((h, w, 3), 114, np.uint8)
    top, left = round((h - nh) / 2 - 0.1), round((w - nw) / 2 - 0.1)
    x[top : top + nh, left : left + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return (x[:, :, ::-1] / 255.0).astype(np.float32)  # HWC RGB


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return 0.0 if u <= 0 else iw * ih / u


def post(out):
    """(4+nc) x N -> list of (box, score, cls) after the app's NMS."""
    cls = out[4:].argmax(0)
    sc = out[4:].max(0)
    keep = np.nonzero(sc > CONF)[0]
    c = sorted(
        (
            (
                out[0, i] - out[2, i] / 2,
                out[1, i] - out[3, i] / 2,
                out[0, i] + out[2, i] / 2,
                out[1, i] + out[3, i] / 2,
            ),
            float(sc[i]),
            int(cls[i]),
        )
        for i in keep
    )
    c.sort(key=lambda d: -d[1])
    res, dead = [], [False] * len(c)
    for i, d in enumerate(c):
        if dead[i]:
            continue
        res.append(d)
        for j in range(i + 1, len(c)):
            if not dead[j] and c[j][2] == d[2] and iou(d[0], c[j][0]) > NMS_IOU:
                dead[j] = True
    return res


def covered(a, b):
    """share of detections in a with a same-class detection in b at IoU >= GATE."""
    hit = sum(any(d[2] == e[2] and iou(d[0], e[0]) >= GATE for e in b) for d in a)
    return hit, len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--tflite", required=True)
    ap.add_argument(
        "--bdd-root",
        default=os.environ.get("BDD_DET_YOLO", "{drive}/d4_work/data/bdd100k_det_yolo"),
    )
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    import onnxruntime as ort
    import tensorflow as tf

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    h, w = sess.get_inputs()[0].shape[2:]
    it = tf.lite.Interpreter(model_path=a.tflite)
    it.allocate_tensors()
    ti, to = it.get_input_details()[0], it.get_output_details()[0]
    nc4 = sess.get_outputs()[0].shape[1]
    hits = [0, 0, 0, 0]
    maxdiff = []
    bdd = Path(a.bdd_root.replace("{drive}", Path(__file__).resolve().anchor.rstrip("\/")))
    for p in sorted((bdd / "images" / "val").glob("*.jpg"))[: a.n]:
        x = letterbox(cv2.imread(str(p)), h, w)
        yo = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][
            0
        ]
        it.set_tensor(ti["index"], x[None])
        it.invoke()
        yt = it.get_tensor(to["index"])[0]
        if yt.shape[0] != nc4:
            yt = yt.T
        maxdiff.append(float(np.abs(yo[4:] - yt[4:]).max()))
        do, dt = post(yo), post(yt)
        h1, n1 = covered(do, dt)
        h2, n2 = covered(dt, do)
        hits = [hits[0] + h1, hits[1] + n1, hits[2] + h2, hits[3] + n2]
    res = {
        "onnx": a.onnx,
        "tflite": a.tflite,
        "images": a.n,
        "tflite_in": ti["shape"].tolist(),
        "tflite_out": to["shape"].tolist(),
        "onnx_dets_matched": hits[0] / max(1, hits[1]),
        "tflite_dets_matched": hits[2] / max(1, hits[3]),
        "n_onnx_dets": hits[1],
        "n_tflite_dets": hits[3],
        "score_absdiff_max_p50": float(np.median(maxdiff)),
    }
    res["gate_pass"] = (
        res["onnx_dets_matched"] >= GATE and res["tflite_dets_matched"] >= GATE
    )
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
