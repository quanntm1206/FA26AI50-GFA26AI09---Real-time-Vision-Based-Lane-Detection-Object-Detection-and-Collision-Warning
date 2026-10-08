"""A73 drive prelabel v2: YOLO detect (+ optional vehicle_type) -> object_frames.jsonl."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PKG / "protocol" / "tracking_protocol_v2.json"
TRACKING_PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
DEFAULT_IMGSZ = int(TRACKING_PROTOCOL["detector"]["inference"]["imgsz"])
DEFAULT_CONF = float(TRACKING_PROTOCOL["detector"]["inference"]["conf"])
DEFAULT_HALF = bool(TRACKING_PROTOCOL["detector"]["inference"]["half"])
BDD = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]
DASHCAM_PAD_H = 1088
DASHCAM_EFF_H = 1080


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def load_queue(path: Path, splits: set[str] | None) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if splits is None:
        return rows
    return [r for r in rows if r.get("split") in splits]


def effective_height(h: int) -> int:
    return DASHCAM_EFF_H if int(h) == DASHCAM_PAD_H else int(h)


def clip_xyxy(box, w: int, h_eff: int) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    return [
        max(0.0, min(float(w), x1)),
        max(0.0, min(float(h_eff), y1)),
        max(0.0, min(float(w), x2)),
        max(0.0, min(float(h_eff), y2)),
    ]


def boxes_from_result(res, w: int, h: int) -> list[dict]:
    h_eff = effective_height(h)
    out: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        label = res.names[int(k)]
        if label not in BDD:
            continue
        xyxy = clip_xyxy(box, w, h_eff)
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue
        out.append({"label": label, "confidence": round(float(c), 4),
                    "xyxy": [round(v, 4) for v in xyxy], "vehicle_type": None})
    return out


def attach_vehicle_types(img: np.ndarray, boxes: list[dict], vt) -> None:
    if vt is None or not boxes:
        return
    fields = vt.classify_frame(img, [(b["label"], b["xyxy"]) for b in boxes])
    for b, f in zip(boxes, fields):
        b["vehicle_type"] = f


def done_frame_files(partial: Path) -> set[str]:
    done: set[str] = set()
    if not partial.is_file():
        return done
    with partial.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                done.add(json.loads(line)["frame_file"])
    return done


def build_manifest(*, model_id: str, weights_sha256: str, protocol_sha256: str,
                   queue_sha256: str, records: list[dict], vt_meta: dict | None) -> dict:
    per_split: Counter[str] = Counter()
    per_class: Counter[str] = Counter()
    for r in records:
        per_split[r["split"]] += 1
        for b in r["boxes"]:
            per_class[b["label"]] += 1
    doc = {
        "schema": "a73-objects-manifest-v2",
        "model_id": model_id,
        "weights_sha256": weights_sha256,
        "protocol_sha256": protocol_sha256,
        "queue_sha256": queue_sha256,
        "detector_inference": {"imgsz": DEFAULT_IMGSZ, "conf": DEFAULT_CONF, "half": DEFAULT_HALF},
        "counts": {"frames": len(records), "per_split": dict(sorted(per_split.items())),
                   "per_class": dict(sorted(per_class.items()))},
    }
    if vt_meta is not None:
        doc["vehicle_type"] = vt_meta
    return doc


def run_prelabel(*, a_root: Path, queue_path: Path, det_result: Path, out_dir: Path,
                 splits: list[str] | None, device: str, resume: bool,
                 vt_car_result: Path | None = None, vt_truck_result: Path | None = None,
                 model=None, predict_fn=None) -> dict:
    a_root, out_dir = Path(a_root), Path(out_dir)
    jsonl = out_dir / "object_frames.jsonl"
    manifest_path = out_dir / "objects_manifest.json"
    partial = jsonl.with_name(jsonl.name + ".partial")
    if jsonl.exists() or manifest_path.exists():
        raise SystemExit(f"refusing to overwrite outputs under {out_dir}")
    if not resume and partial.exists():
        raise SystemExit(f"refusing to overwrite {partial} (pass --resume)")
    split_set = set(splits) if splits else None
    rows = load_queue(queue_path, split_set)
    queue_sha, protocol_sha = sha256_file(queue_path), sha256_file(PROTOCOL_PATH)
    r = json.loads(Path(det_result).read_text(encoding="utf-8"))
    model_id = r["model"]
    sys.path[:0] = [str(PKG / "machine")]
    from vehicle_type_infer import resolve_weights  # noqa: E402
    weights = resolve_weights(Path(det_result), r)
    weights_sha = r["best_pt"]["sha256"]
    if model is None:
        from ultralytics import YOLO  # noqa: E402
        model = YOLO(str(weights))
    vt = vt_meta = None
    if vt_car_result or vt_truck_result:
        if not (vt_car_result and vt_truck_result):
            raise SystemExit("--vt-car-result and --vt-truck-result go together")
        from vehicle_type_infer import VehicleTypeClassifier  # noqa: E402
        vt = VehicleTypeClassifier(vt_car_result, vt_truck_result, device=device, half=DEFAULT_HALF)
        vt_meta = {"mode": "frame", "half": DEFAULT_HALF}
    done = done_frame_files(partial) if resume else set()
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and partial.exists() else "w"
    wrote = skipped = 0
    import cv2  # noqa: E402
    with partial.open(mode, encoding="utf-8", newline=chr(10)) as fh:
        for row in rows:
            ff = row["frame_file"]
            if ff in done:
                skipped += 1
                continue
            img_path = a_root / ff
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if img is None:
                raise SystemExit(f"unreadable image: {img_path}")
            h, w = img.shape[:2]
            if predict_fn is not None:
                res = predict_fn(model, img)
            else:
                res = model.predict(img, imgsz=DEFAULT_IMGSZ, conf=DEFAULT_CONF,
                                    half=DEFAULT_HALF, device=device, verbose=False)[0]
            boxes = boxes_from_result(res, w, h)
            attach_vehicle_types(img, boxes, vt)
            rec = {
                "frame_file": ff, "split": row.get("split"), "source": row.get("source"),
                "session": row.get("session"),
                "video_ms": float(row["video_ms"]) if row.get("video_ms") not in (None, "") else None,
                "image_wh": [int(w), int(h)], "image_height_effective": int(effective_height(h)),
                "boxes": boxes, "status": "pseudo_v2",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
            fh.flush()
            wrote += 1
            done.add(ff)
    records = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = build_manifest(
        model_id=model_id,
        weights_sha256=weights_sha,
        protocol_sha256=protocol_sha,
        queue_sha256=queue_sha,
        records=records,
        vt_meta=vt_meta,
    )
    refuse_overwrite(manifest_path)
    man_partial = manifest_path.with_name(manifest_path.name + ".partial")
    man_partial.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + chr(10),
        encoding="utf-8",
        newline=chr(10),
    )
    man_partial.replace(manifest_path)
    partial.replace(jsonl)
    return {
        "out": str(out_dir),
        "frames_written": wrote,
        "frames_skipped_resume": skipped,
        "frames_total": len(records),
        "manifest": str(manifest_path),
        "jsonl": str(jsonl),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--det-result", type=Path, required=True)
    ap.add_argument("--vt-car-result", type=Path, default=None)
    ap.add_argument("--vt-truck-result", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["eval", "embargo", "pool"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    summary = run_prelabel(
        a_root=a.a_root,
        queue_path=a.queue,
        det_result=a.det_result,
        out_dir=a.out,
        splits=a.splits,
        device=a.device,
        resume=a.resume,
        vt_car_result=a.vt_car_result,
        vt_truck_result=a.vt_truck_result,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

