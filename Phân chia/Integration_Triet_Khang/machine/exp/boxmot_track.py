from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BDD = ["pedestrian", "rider", "car", "truck", "bus", "train",
       "motorcycle", "bicycle", "traffic light", "traffic sign"]
TRACKER_CHOICES = ["ocsort", "deepocsort", "botsort_ul_reid"]


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def dets_from_yolo_result(result) -> np.ndarray:
    """Extract Nx6 [x1,y1,x2,y2,conf,cls] from ultralytics result boxes."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 6), dtype=np.float32)
    xyxy = boxes.xyxy.cpu().numpy().reshape(-1, 4)
    conf = boxes.conf.cpu().numpy().reshape(-1, 1)
    cls = boxes.cls.cpu().numpy().reshape(-1, 1)
    return np.concatenate([xyxy, conf, cls], axis=1).astype(np.float32)


def boxmot_update_to_detections(tracks: np.ndarray, names: dict, w: int, h: int) -> list[dict]:
    """Convert boxmot output (Nx8: x1y1x2y2 id conf cls idx) to det dicts."""
    dets = []
    if tracks is None or len(tracks) == 0:
        return dets
    for row in tracks:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        tid = int(row[4])
        conf = float(row[5])
        cls_id = int(row[6])
        label = names.get(cls_id, str(cls_id))
        x1 = max(0.0, x1); y1 = max(0.0, y1)
        x2 = min(float(w), x2); y2 = min(float(h), y2)
        dets.append({
            "track_id": str(tid),
            "class_id": cls_id,
            "label": label,
            "confidence": round(conf, 4),
            "bbox_xyxy_px": [x1, y1, x2, y2],
        })
    return dets


def build_frame_row(frame_index: int, detections: list[dict], tracker_name: str,
                    timing_ms: float, w: int, h: int) -> dict:
    """Build a track_frame_v1-compatible JSONL row."""
    return {
        "schema": "track-frame-v1",
        "image_wh": [w, h],
        "source": {"frame_index": frame_index},
        "model": {"tracker": tracker_name},
        "detections": detections,
        "timing_ms": {"tracker": round(timing_ms, 3)},
    }


def _make_botsort_yaml(weights: Path, tmp_dir: Path, reid_weights: str) -> Path:
    import ultralytics
    import yaml
    src = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"
    if not src.is_file():
        raise SystemExit(f"botsort.yaml not found at {src}")
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["with_reid"] = True
    cfg["model"] = "auto"  # Ultralytics BoT-SORT ReID: "auto" = reuse detector features (boxmot OSNet weights do not apply here)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_yaml = tmp_dir / "botsort_reid.yaml"
    out_yaml.write_text(yaml.dump(cfg), encoding="utf-8", newline=chr(10))
    return out_yaml

def run_sequence_boxmot(
    weights: Path,
    seq_images_dir: Path,
    seq_name: str,
    tracker_name: str,
    out_jsonl: Path,
    reid_weights: str = "osnet_x0_25_msmt17.pt",
) -> dict:
    refuse_overwrite(out_jsonl)
    if tracker_name != "botsort_ul_reid":
        try:
            import boxmot
        except ImportError as e:
            raise SystemExit(
                f"boxmot not installed (needed for {tracker_name}). "
                "pip install boxmot"
                f" | error: {e}"
            ) from e
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
    img_paths = sorted(
        p for p in Path(seq_images_dir).iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not img_paths:
        raise SystemExit(f"No images in {seq_images_dir}")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    import cv2
    # Match tracking_compare_p2_protocol_v1 detector settings.
    det_imgsz, det_conf, det_half = 960, 0.25, True
    if tracker_name == "botsort_ul_reid":
        tmp_dir = out_jsonl.parent / "_botsort_tmp"
        botsort_yaml = _make_botsort_yaml(weights, tmp_dir, reid_weights)
        for fi, img_p in enumerate(img_paths):
            raw = np.fromfile(str(img_p), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            result = model.track(
                img, persist=True, tracker=str(botsort_yaml),
                imgsz=det_imgsz, conf=det_conf, half=det_half, verbose=False,
            )[0]
            elapsed = (time.perf_counter() - t0) * 1000
            dets_raw = []
            if result.boxes is not None and len(result.boxes):
                ids = result.boxes.id
                for i, (box, c, k) in enumerate(zip(
                    result.boxes.xyxy.tolist(),
                    result.boxes.conf.tolist(),
                    result.boxes.cls.tolist(),
                )):
                    tid = int(ids[i]) if ids is not None else -1
                    label = names.get(int(k), str(int(k)))
                    dets_raw.append({
                        "track_id": str(tid),
                        "class_id": int(k),
                        "label": label,
                        "confidence": round(float(c), 4),
                        "bbox_xyxy_px": [float(v) for v in box],
                    })
            rows.append(build_frame_row(fi, dets_raw, tracker_name, elapsed, w, h))
    else:
        import boxmot as bm
        if tracker_name == "ocsort":
            tracker = bm.OcSort(min_conf=det_conf)
        elif tracker_name == "deepocsort":
            tracker = bm.DeepOcSort(
                reid_weights=reid_weights,
                device="0",
                half=det_half,
            )
        else:
            raise SystemExit(f"Unknown tracker: {tracker_name}")
        for fi, img_p in enumerate(img_paths):
            raw = np.fromfile(str(img_p), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            result = model.predict(
                img, imgsz=det_imgsz, conf=det_conf, half=det_half, verbose=False,
            )[0]
            dets_arr = dets_from_yolo_result(result)
            tracks = tracker.update(dets_arr, img)
            elapsed = (time.perf_counter() - t0) * 1000
            dets_out = boxmot_update_to_detections(tracks, names, w, h)
            rows.append(build_frame_row(fi, dets_out, tracker_name, elapsed, w, h))
    lines = [json.dumps(r) for r in rows]
    out_jsonl.write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))
    return {"sequence": seq_name, "frames": len(rows)}


def run_boxmot(
    weights: Path,
    kitti: Path,
    out: Path,
    sequences: list[str] | None = None,
    tracker: str = "ocsort",
    reid_weights: str = "osnet_x0_25_msmt17.pt",
) -> dict:
    jsonl_dir = Path(out) / "kitti_tracks"
    image_root = Path(kitti) / "training" / "image_02"
    if sequences is None:
        sequences = sorted(p.name for p in image_root.iterdir() if p.is_dir())
    results = []
    for seq in sequences:
        out_jsonl = jsonl_dir / f"{seq}.jsonl"
        if out_jsonl.exists():
            print(f"skipping existing {seq}")
            continue
        r = run_sequence_boxmot(weights, image_root / seq, seq, tracker, out_jsonl, reid_weights)
        results.append(r)
        print(json.dumps(r))
    summary = {"sequences": sequences, "per_sequence": results}
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BoxMOT tracker for KITTI sequences")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--tracker", choices=TRACKER_CHOICES, default="ocsort")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reid-weights", default="osnet_x0_25_msmt17.pt")
    a = ap.parse_args(argv)
    run_boxmot(a.weights, a.kitti, a.out, a.sequences, a.tracker, a.reid_weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
