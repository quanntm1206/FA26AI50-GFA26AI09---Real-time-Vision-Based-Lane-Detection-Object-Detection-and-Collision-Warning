#!/usr/bin/env python3
"""Evaluate phone YOLO ONNX (fp32 / int8conv) on BDD100K val with app pre/post.

Protocol: configs/validation/validation_protocol_v1.json section "object".
Offline research only — not a safety system.

  PYTHONPATH=src python scripts/validation/eval_yolo_onnx_bdd.py \\
    --onnx model.onnx --data data.yaml --imgsz 320 --out out_dir
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas_baselines.app.phone_yolo import (  # noqa: E402
    CURVE_CONF,
    DEFAULT_CONF,
    DEFAULT_IOU,
    DetBox,
    ap_per_class_coco,
    decode_and_nms,
    letterbox_meta,
    letterbox_nchw,
    percentile,
    precision_recall_at_conf,
)
from object_common import (  # noqa: E402
    parse_data_yaml,
    write_json,
    write_summary_md,
    yolo_label_to_xyxy,
)

NOTE = "offline research analysis; not a real-vehicle safety system"


def letterbox_nchw_cv2(image_rgb: np.ndarray, meta, pad_value: int = 114) -> np.ndarray:
    """Production letterbox with OpenCV bilinear resize (matches Bitmap filter=true better)."""
    import cv2

    src_h, src_w = image_rgb.shape[:2]
    size = meta.input_size
    new_w = max(1, int(src_w * meta.scale))
    new_h = max(1, int(src_h * meta.scale))
    scaled = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad = float(pad_value) / 255.0
    out = np.full((3, size, size), pad, dtype=np.float32)
    pad_x, pad_y = int(meta.pad_x), int(meta.pad_y)
    rgb = scaled.astype(np.float32) / 255.0
    out[0, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = rgb[:, :, 0]
    out[1, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = rgb[:, :, 1]
    out[2, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = rgb[:, :, 2]
    return out[None, ...]


def _list_images(images_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)


def _load_gt(label_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.is_file():
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    boxes, cls = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parsed = yolo_label_to_xyxy(line, img_w, img_h)
        if parsed is None:
            continue
        c, b = parsed
        boxes.append(b)
        cls.append(c)
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    return np.stack(boxes), np.asarray(cls, dtype=int)


def _dets_arrays(dets: list[DetBox]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not dets:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    return (
        np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64),
        np.array([d.score for d in dets], dtype=np.float64),
        np.array([d.class_id for d in dets], dtype=int),
    )


def run_eval(
    onnx_path: Path,
    data_yaml: Path,
    out_dir: Path,
    *,
    imgsz: int = 320,
    max_images: int | None = None,
    use_cv2_letterbox: bool = True,
) -> dict:
    import cv2
    import onnxruntime as ort

    meta_data = parse_data_yaml(data_yaml)
    names = list(meta_data["names"])
    images = _list_images(Path(meta_data["val_images"]))
    if max_images is not None:
        images = images[: max_images]
    labels_dir = Path(meta_data["val_labels"])

    so = ort.SessionOptions()
    latencies: dict[int, list[float]] = {1: [], 4: []}

    def _session(threads: int):
        s = ort.SessionOptions()
        s.intra_op_num_threads = threads
        s.inter_op_num_threads = threads
        return ort.InferenceSession(str(onnx_path), sess_options=s, providers=["CPUExecutionProvider"])

    sess1 = _session(1)
    input_name = sess1.get_inputs()[0].name
    # warm-up + collect detections with 1-thread session; time both thread settings
    pred_boxes, pred_scores, pred_cls = [], [], []
    gt_boxes, gt_cls = [], []

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lb_meta = letterbox_meta(w, h, imgsz)
        if use_cv2_letterbox:
            tensor = letterbox_nchw_cv2(rgb, lb_meta)
        else:
            tensor = letterbox_nchw(rgb, lb_meta)

        t0 = time.perf_counter()
        raw = sess1.run(None, {input_name: tensor})[0]
        latencies[1].append((time.perf_counter() - t0) * 1000.0)

        dets_curve = decode_and_nms(
            raw, len(names), names, lb_meta, conf_thresh=CURVE_CONF, iou_thresh=DEFAULT_IOU
        )
        pb, ps, pc = _dets_arrays(dets_curve)
        pred_boxes.append(pb)
        pred_scores.append(ps)
        pred_cls.append(pc)

        label_path = labels_dir / (img_path.stem + ".txt")
        gb, gc = _load_gt(label_path, w, h)
        gt_boxes.append(gb)
        gt_cls.append(gc)

    # 4-thread latency pass (timing only)
    sess4 = _session(4)
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lb_meta = letterbox_meta(w, h, imgsz)
        tensor = letterbox_nchw_cv2(rgb, lb_meta) if use_cv2_letterbox else letterbox_nchw(rgb, lb_meta)
        t0 = time.perf_counter()
        sess4.run(None, {input_name: tensor})
        latencies[4].append((time.perf_counter() - t0) * 1000.0)

    class_ids = list(range(len(names)))
    metrics = ap_per_class_coco(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, class_ids)
    opr = precision_recall_at_conf(
        pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, conf=DEFAULT_CONF, iou_thr=0.50
    )
    ap_named = {names[i]: metrics["AP50_95_per_class"].get(i, 0.0) for i in class_ids}

    result = {
        "schema": "object-phone-onnx-bdd-v1",
        "onnx": str(onnx_path),
        "data": str(data_yaml),
        "imgsz": imgsz,
        "num_images": len(pred_boxes),
        "class_names": names,
        "mAP50": metrics["mAP50"],
        "mAP50_95": metrics["mAP50_95"],
        "AP50_95_per_class": ap_named,
        "operating_point": opr,
        "latency_ms": {
            "threads_1": {"p50": percentile(latencies[1], 0.50), "p95": percentile(latencies[1], 0.95)},
            "threads_4": {"p50": percentile(latencies[4], 0.50), "p95": percentile(latencies[4], 0.95)},
        },
        "note": NOTE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "result.json", result)
    write_summary_md(
        out_dir / "summary.md",
        "Phone YOLO ONNX BDD val",
        [
            ("onnx", onnx_path.name),
            ("images", str(result["num_images"])),
            ("mAP50", f"{result['mAP50']:.4f}"),
            ("mAP50_95", f"{result['mAP50_95']:.4f}"),
            ("P@0.30", f"{opr['precision']:.4f}"),
            ("R@0.30", f"{opr['recall']:.4f}"),
            ("lat1_p50_ms", str(result["latency_ms"]["threads_1"]["p50"])),
            ("lat4_p50_ms", str(result["latency_ms"]["threads_4"]["p50"])),
        ],
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phone YOLO ONNX BDD100K val evaluation (app decode)")
    ap.add_argument("--onnx", type=Path, required=True, help="phone fp32 or int8conv ONNX")
    ap.add_argument("--data", type=Path, required=True, help="YOLO det pack v2 data.yaml")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-images", type=int, default=None, help="optional cap for smoke runs")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_eval(args.onnx, args.data, args.out, imgsz=args.imgsz, max_images=args.max_images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
