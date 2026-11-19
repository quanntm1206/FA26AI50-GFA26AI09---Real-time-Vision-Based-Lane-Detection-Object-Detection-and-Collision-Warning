"""Resumable, unreviewed YOLO box suggestions for A73 Vietnam frames.

The local yolov10s.pt is a COCO checkpoint, not a measured BDD100K/Vietnam
"best.pt". Keep source COCO ids and explicit conservative BDD label mapping.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, __version__ as ultralytics_version


COCO_TO_BDD = {"person": "pedestrian", "bicycle": "bicycle", "car": "car",
               "motorcycle": "motorcycle", "bus": "bus", "train": "train",
               "truck": "truck", "traffic light": "traffic light", "stop sign": "traffic sign"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def result_boxes(result, names: dict[int, str]) -> list[dict]:
    output = []
    for box in result.boxes:
        source_id = int(box.cls.item())
        source_name = names[source_id]
        target = COCO_TO_BDD.get(source_name)
        if target is None:
            continue
        xyxy = [round(float(x), 1) for x in box.xyxy[0].tolist()]
        output.append({"label": target, "source_class": source_name, "source_id": source_id,
                       "confidence": round(float(box.conf.item()), 5), "xyxy": xyxy})
    return output


def overlay(image: np.ndarray, boxes: list[dict], path: Path) -> None:
    h, w = image.shape[:2]
    scale = min(960 / w, 540 / h)
    canvas = cv2.resize(image, (round(w * scale), round(h * scale)))
    for box in boxes:
        x1, y1, x2, y2 = [round(v * scale) for v in box["xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(canvas, f"{box['label']} {box['confidence']:.2f}", (x1, max(15, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    with args.queue.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    model = YOLO(str(args.weights))
    names = {int(k): v for k, v in model.names.items()}
    metadata = {"schema": "a73-unreviewed-object-pseudo-v1", "queue_sha256": digest(args.queue),
                "weights": str(args.weights), "weights_sha256": digest(args.weights),
                "source_classes": {str(k): v for k, v in names.items()}, "source_class_space": "COCO80",
                "class_map": COCO_TO_BDD, "ultralytics_version": ultralytics_version,
                "conf_threshold": args.conf, "ground_truth": False, "accuracy": None,
                "note": "No rider pseudo class; person->pedestrian and stop sign->traffic sign need human review."}
    manifest = args.out / "objects_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Existing object manifest differs; use a new output directory")
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output = args.out / "object_frames.jsonl"
    done = set()
    if output.exists():
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["status"] == "pseudo":
                    done.add(item["frame_file"])
    counts = Counter()
    with output.open("a", encoding="utf-8") as stream:
        for row in rows:
            relative = Path(row["frame_file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe frame path: {relative}")
            if row["frame_file"] in done:
                continue
            if args.limit and sum(counts.values()) >= args.limit:
                break
            try:
                image = read_image(args.images_root / relative)
                prediction = model.predict(image, imgsz=640, conf=args.conf, device=args.device, verbose=False)[0]
                boxes = result_boxes(prediction, names)
                overlay(image, boxes, args.out / "overlays" / relative.with_suffix(".jpg"))
                item = {"frame_file": row["frame_file"], "status": "pseudo", "source": row["source"],
                        "session": row["session"], "video_ms": row["video_ms"],
                        "image_width": image.shape[1], "image_height": image.shape[0], "boxes": boxes}
                counts["pseudo"] += 1
            except Exception as exc:
                item = {"frame_file": row["frame_file"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                counts["error"] += 1
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            if sum(counts.values()) % 100 == 0:
                print(json.dumps({"processed_this_run": sum(counts.values()), "errors": counts["error"]}), flush=True)
    return {"queue_rows": len(rows), "already_done": len(done), "processed_this_run": dict(counts), "output": str(output)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "images-root", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=0)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
