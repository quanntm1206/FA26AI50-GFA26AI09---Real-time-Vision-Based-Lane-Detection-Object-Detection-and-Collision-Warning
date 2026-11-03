#!/usr/bin/env python3
"""Cross-domain KITTI Tracking 2D eval (every 5th frame, all 21 sequences).

Mapping (protocol): Car/Van->car, Truck->truck, Pedestrian->pedestrian,
Cyclist->bicycle/rider. DontCare: ignore dets with IoA >= 0.5.

Offline research only — not a safety system.

  PYTHONPATH=src python scripts/validation/eval_kitti_cross_domain.py \\
    --kitti-root <Tracking> --weights model.pt --out out_dir
  # or --onnx phone.onnx for the app decode path
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas_baselines.app.phone_yolo import (  # noqa: E402
    CURVE_CONF,
    DEFAULT_IOU,
    DetBox,
    EVAL_CLASS_NAMES,
    ap_per_class_coco,
    decode_and_nms,
    filter_dontcare,
    letterbox_meta,
    letterbox_nchw,
    map_kitti_type,
    map_pred_class_name,
)
from object_common import parse_kitti_label_line, write_json, write_summary_md  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
FRAME_STRIDE = 5
NUM_SEQ = 21


def list_eval_frames(kitti_root: Path, stride: int = FRAME_STRIDE) -> list[tuple[str, int, Path]]:
    """Return (seq, frame_idx, image_path) for image_02 every stride-th frame."""
    img_root = kitti_root / "training" / "image_02"
    if not img_root.is_dir():
        img_root = kitti_root / "image_02"
    frames: list[tuple[str, int, Path]] = []
    for seq_i in range(NUM_SEQ):
        seq = f"{seq_i:04d}"
        seq_dir = img_root / seq
        if not seq_dir.is_dir():
            continue
        images = sorted(seq_dir.glob("*.png")) + sorted(seq_dir.glob("*.jpg"))
        for img in images:
            try:
                idx = int(img.stem)
            except ValueError:
                continue
            if idx % stride == 0:
                frames.append((seq, idx, img))
    return frames


def load_frame_labels(label_path: Path, frame_idx: int) -> tuple[list[DetBox], list[DetBox]]:
    """Return (mapped GT dets with eval class ids, DontCare regions)."""
    gts: list[DetBox] = []
    dontcares: list[DetBox] = []
    if not label_path.is_file():
        return gts, dontcares
    name_to_id = {n: i for i, n in enumerate(EVAL_CLASS_NAMES)}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parsed = parse_kitti_label_line(line)
        if parsed is None or parsed["frame"] != frame_idx:
            continue
        typ = parsed["type"]
        bbox = parsed["bbox"]
        if typ == "DontCare":
            dontcares.append(DetBox(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), 1.0, -1, "DontCare"))
            continue
        mapped = map_kitti_type(typ)
        if mapped is None:
            continue
        cid = name_to_id[mapped]
        gts.append(DetBox(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), 1.0, cid, mapped))
    return gts, dontcares


def predict_onnx(
    onnx_path: Path,
    image_bgr: np.ndarray,
    class_names: list[str],
    imgsz: int = 320,
    conf_thresh: float = CURVE_CONF,
    iou_thresh: float = DEFAULT_IOU,
) -> list[DetBox]:
    import cv2
    import onnxruntime as ort
    from eval_yolo_onnx_bdd import letterbox_nchw_cv2

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    meta = letterbox_meta(w, h, imgsz)
    tensor = letterbox_nchw_cv2(rgb, meta)
    sess = getattr(predict_onnx, "_sess", None)
    if sess is None or getattr(predict_onnx, "_path", None) != str(onnx_path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        predict_onnx._sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        predict_onnx._path = str(onnx_path)
        predict_onnx._input = predict_onnx._sess.get_inputs()[0].name
    raw = predict_onnx._sess.run(None, {predict_onnx._input: tensor})[0]
    return decode_and_nms(
        raw, len(class_names), class_names, meta, conf_thresh=conf_thresh, iou_thresh=iou_thresh
    )


def predict_ultralytics(weights: Path, image_bgr: np.ndarray, imgsz: int) -> list[DetBox]:
    from ultralytics import YOLO

    model = getattr(predict_ultralytics, "_model", None)
    if model is None or getattr(predict_ultralytics, "_path", None) != str(weights):
        predict_ultralytics._model = YOLO(str(weights))
        predict_ultralytics._path = str(weights)
    res = predict_ultralytics._model.predict(image_bgr, imgsz=imgsz, conf=CURVE_CONF, iou=0.5, verbose=False)[0]
    names = res.names
    dets: list[DetBox] = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    for i in range(len(xyxy)):
        cid = int(cls[i])
        name = names.get(cid, str(cid)) if isinstance(names, dict) else names[cid]
        dets.append(DetBox(float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]), float(conf[i]), cid, str(name)))
    return dets


def remap_preds_to_eval(dets: list[DetBox]) -> list[DetBox]:
    name_to_id = {n: i for i, n in enumerate(EVAL_CLASS_NAMES)}
    out: list[DetBox] = []
    for d in dets:
        mapped = map_pred_class_name(d.class_name)
        if mapped is None:
            continue
        out.append(DetBox(d.x1, d.y1, d.x2, d.y2, d.score, name_to_id[mapped], mapped))
    return out


def run(
    kitti_root: Path,
    out_dir: Path,
    *,
    weights: Path | None = None,
    onnx: Path | None = None,
    class_names: list[str] | None = None,
    imgsz: int = 640,
    stride: int = FRAME_STRIDE,
) -> dict[str, Any]:
    import cv2

    if (weights is None) == (onnx is None):
        raise ValueError("provide exactly one of --weights or --onnx")
    if class_names is None:
        # BDD order used by phone / project detectors
        class_names = [
            "pedestrian", "rider", "car", "truck", "bus", "train",
            "motorcycle", "bicycle", "traffic light", "traffic sign",
        ]

    label_root = kitti_root / "training" / "label_02"
    if not label_root.is_dir():
        label_root = kitti_root / "label_02"

    frames = list_eval_frames(kitti_root, stride=stride)
    pred_boxes, pred_scores, pred_cls = [], [], []
    gt_boxes, gt_cls = [], []

    for seq, frame_idx, img_path in frames:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        if onnx is not None:
            raw_dets = predict_onnx(onnx, bgr, class_names, imgsz=320 if imgsz == 640 else imgsz)
        else:
            assert weights is not None
            raw_dets = predict_ultralytics(weights, bgr, imgsz=imgsz)
        gts, dontcares = load_frame_labels(label_root / f"{seq}.txt", frame_idx)
        dets = filter_dontcare(remap_preds_to_eval(raw_dets), dontcares, ioa_thresh=0.5)

        if dets:
            pred_boxes.append(np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64))
            pred_scores.append(np.array([d.score for d in dets], dtype=np.float64))
            pred_cls.append(np.array([d.class_id for d in dets], dtype=int))
        else:
            pred_boxes.append(np.zeros((0, 4)))
            pred_scores.append(np.zeros(0))
            pred_cls.append(np.zeros(0, dtype=int))

        if gts:
            gt_boxes.append(np.array([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float64))
            gt_cls.append(np.array([g.class_id for g in gts], dtype=int))
        else:
            gt_boxes.append(np.zeros((0, 4)))
            gt_cls.append(np.zeros(0, dtype=int))

    class_ids = list(range(len(EVAL_CLASS_NAMES)))
    # mAP50 only for report (protocol: mAP50 per mapped class)
    metrics = ap_per_class_coco(
        pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, class_ids,
        iou_thresholds=(0.50,),
    )
    ap50 = {
        EVAL_CLASS_NAMES[i]: metrics["AP50_per_class"].get(i, 0.0) for i in class_ids
    }
    payload = {
        "schema": "object-kitti-cross-domain-v1",
        "kitti_root": str(kitti_root),
        "weights": str(weights) if weights else None,
        "onnx": str(onnx) if onnx else None,
        "frame_stride": stride,
        "num_frames": len(pred_boxes),
        "mAP50": metrics["mAP50"],
        "AP50_per_class": ap50,
        "mapping": {
            "Car/Van": "car",
            "Truck": "truck",
            "Pedestrian": "pedestrian",
            "Cyclist": "bicycle_rider",
        },
        "dontcare_ioa": 0.5,
        "note": NOTE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "result.json", payload)
    write_summary_md(
        out_dir / "summary.md",
        "KITTI cross-domain mAP50",
        [("frames", str(payload["num_frames"])), ("mAP50", f"{payload['mAP50']:.4f}")]
        + [(k, f"{v:.4f}") for k, v in ap50.items()],
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="KITTI Tracking cross-domain mAP50 (report)")
    ap.add_argument("--kitti-root", type=Path, required=True, help="KITTI Tracking root")
    ap.add_argument("--weights", type=Path, default=None, help="ultralytics .pt")
    ap.add_argument("--onnx", type=Path, default=None, help="phone ONNX (app decode)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stride", type=int, default=FRAME_STRIDE)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(
        args.kitti_root,
        args.out,
        weights=args.weights,
        onnx=args.onnx,
        imgsz=args.imgsz,
        stride=args.stride,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
