"""Add D1 detector boxes and the truck sub-type head to E1 CARLA tracks.

Runs in the WSL training venv (torch + ultralytics). Reads CARLA frames, does not print pixels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


TRUCK_CLASSES = ("articulated_truck", "pickup", "single_unit_truck", "work_van")


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def _crop(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.08
    crop = image[int(max(0, y1 - my)):int(min(h, y2 + my)), int(max(0, x1 - mx)):int(min(w, x2 + mx))]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    return crop


def _probs(model, crop) -> dict | None:
    if crop is None:
        return None
    result = model.predict(crop, verbose=False)[0]
    names = result.names
    data = result.probs.data.detach().float().cpu().numpy()
    if data.ndim != 1:
        data = np.asarray(data).reshape(-1)
    if data.shape[0] != len(TRUCK_CLASSES):
        # trust the model's own names
        return {str(names[i]): float(data[i]) for i in range(data.shape[0])}
    return {TRUCK_CLASSES[i] if i not in names else str(names[i]): float(data[i]) for i in range(len(data))}


def _truck_box(result, names) -> list[float] | None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best = None
    best_score = -1.0
    for xyxy, cls, conf in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
        label = str(names[int(cls)])
        if label != "truck":
            continue
        if float(conf) > best_score:
            best_score = float(conf)
            best = [float(v) for v in xyxy]
    return best


def annotate(tracks_path: Path, frames_root: Path, detector_pt: Path, truck_pt: Path, out_path: Path) -> dict:
    from ultralytics import YOLO

    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    blob = json.loads(tracks_path.read_text(encoding="utf-8"))
    detector = YOLO(str(detector_pt))
    head = YOLO(str(truck_pt))
    n_det = 0
    n_frames = 0
    for track in blob["tracks"]:
        frame_dir = frames_root / track["track_id"]
        for index, frame in enumerate(track["frames"]):
            n_frames += 1
            path = frame_dir / f"{index:04d}.png"
            frame["box_xyxy_det"] = None
            frame["subtype_probs_det"] = None
            frame["subtype_probs"] = None
            if not path.is_file():
                continue
            image = cv2.imread(str(path))
            if image is None:
                continue
            det = detector.predict(image, verbose=False, conf=0.25)[0]
            names = det.names
            box = _truck_box(det, names)
            frame["box_xyxy_det"] = box
            if box is not None:
                n_det += 1
                frame["subtype_probs_det"] = _probs(head, _crop(image, box))
            gt = frame.get("box_xyxy")
            if gt is not None:
                frame["subtype_probs"] = _probs(head, _crop(image, gt))
    blob["detector"] = {"weights": str(detector_pt), "truck_head": str(truck_pt), "n_frames": n_frames, "n_truck_dets": n_det}
    out_path.write_text(json.dumps(blob), encoding="utf-8")
    return blob["detector"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--truck-head", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = annotate(args.tracks, args.frames, args.detector, args.truck_head, args.out)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
