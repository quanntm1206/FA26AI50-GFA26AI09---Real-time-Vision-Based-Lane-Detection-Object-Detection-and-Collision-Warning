"""Export the A73 fine-tuned YOLOv8s detector to ONNX for the Android prototype and check parity.

Parity: onnxruntime (CPU) raw output vs the PyTorch model on the same letterboxed inputs, then
boxes after the same NMS -> matched IoU. Writes a manifest with sha256 + parity numbers.
Research prototype only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def letterbox(bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def to_tensor(lb_bgr: np.ndarray) -> np.ndarray:
    rgb = lb_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def decode(raw: np.ndarray, conf: float = 0.25, iou: float = 0.5) -> np.ndarray:
    """raw (1, 4+nc, N) -> (K, 6) xyxy, score, cls after class-agnostic-per-class NMS."""
    p = raw[0].T
    scores = p[:, 4:]
    cls = scores.argmax(1)
    sc = scores[np.arange(len(p)), cls]
    keep = sc >= conf
    p, cls, sc = p[keep], cls[keep], sc[keep]
    if not len(p):
        return np.zeros((0, 6), np.float32)
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    out = []
    for c in np.unique(cls):
        m = cls == c
        b, s = xyxy[m], sc[m]
        idx = cv2.dnn.NMSBoxes(
            [[float(x0), float(y0), float(x1 - x0), float(y1 - y0)] for x0, y0, x1, y1 in b], s.tolist(), conf, iou
        )
        for i in np.array(idx).reshape(-1):
            out.append([*b[i], s[i], c])
    return np.array(out, np.float32).reshape(-1, 6)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def sample_frames(video: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, bgr = cap.read()
        if ok:
            frames.append(bgr)
    cap.release()
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[320, 416])
    ap.add_argument("--video", type=Path, required=True, help="A73 session mp4 for parity frames")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    frames = sample_frames(args.video, args.frames)
    model = YOLO(str(args.weights))
    names = model.names
    manifest = {
        "schema": "phone-model-manifest-v1",
        "source_weights": str(args.weights),
        "source_sha256": sha256_file(args.weights),
        "class_names": [names[i] for i in sorted(names)],
        "input": "RGB float32 [0,1], NCHW, letterbox pad 114, centred",
        "output": "(1, 4+nc, N) cx,cy,w,h in input pixels + class scores; NMS done by the app",
        "parity_video": args.video.name,
        "parity_frames": len(frames),
        "models": [],
        "note": "research prototype, not a safety system",
    }
    torch_model = model.model.float().eval()
    for size in args.imgsz:
        exported = Path(model.export(format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False, nms=False))
        dst = args.out / f"yolov8s_a73_{size}.onnx"
        shutil.copyfile(exported, dst)
        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        ious, matched, total_t, max_abs = [], 0, 0, 0.0
        for bgr in frames:
            x = to_tensor(letterbox(bgr, size))
            with torch.no_grad():
                ref = torch_model(torch.from_numpy(x))
                ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
            got = sess.run(None, {name: x})[0]
            max_abs = max(max_abs, float(np.abs(ref - got).max()))
            bt, bo = decode(ref), decode(got)
            total_t += len(bt)
            for b in bt:
                same = bo[bo[:, 5] == b[5]] if len(bo) else bo
                best = max((iou(b, o) for o in same), default=0.0)
                ious.append(best)
                matched += best >= 0.9
        entry = {
            "file": dst.name,
            "imgsz": size,
            "sha256": sha256_file(dst),
            "bytes": dst.stat().st_size,
            "parity_boxes_torch": total_t,
            "parity_matched_iou_ge_0_9": int(matched),
            "parity_match_rate": (matched / total_t) if total_t else None,
            "parity_iou_min": min(ious) if ious else None,
            "raw_max_abs_diff": max_abs,
        }
        entry["parity_pass"] = bool(total_t and matched / total_t >= 0.98)
        manifest["models"].append(entry)
        print(json.dumps(entry))
    (args.out / "phone_models_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0 if all(m["parity_pass"] for m in manifest["models"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
