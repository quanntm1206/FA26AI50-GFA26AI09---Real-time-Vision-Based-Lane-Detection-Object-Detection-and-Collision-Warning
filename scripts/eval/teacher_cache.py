"""Cache teacher (D1 YOLO, 7 classes) detections so the phone-vs-teacher metrics never rerun the GPU model.

Two modes, both resumable (an existing --out file is loaded and finished entries are skipped):

  clip    teacher boxes on the frames of an A73 phone run, one frame per --every-ms of video time. Frame times come from
          tracks.csv (predicted == 0 rows), the frame is resized to the phone bitmap size (img_w x img_h from lanes.csv)
          so the boxes share the coordinates of the phone boxes.
  images  teacher boxes on a list of still images (e.g. BDD100K val), in original image pixels, batch 16.

Examples (GPU python in WSL, ultralytics 8.4.x):

  ~/adas_object_work/.venv/bin/python scripts/eval/teacher_cache.py clip \
      --run <run dir with tracks.csv + lanes.csv> --clip /mnt/d/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4 \
      --weights /mnt/d/FA26AI71_d4/d1_rfs_best.pt --out teacher_clip.json --every-ms 1000 --imgsz 960 --conf-min 0.05

  ~/adas_object_work/.venv/bin/python scripts/eval/teacher_cache.py images \
      --list image_paths.txt --weights /mnt/d/FA26AI71_d4/d1_rfs_best.pt --out teacher_images.json --imgsz 960 --conf-min 0.001

The pure functions (select_frames, boxes_to_records, scale_boxes) need numpy only. torch, ultralytics and cv2 are imported
inside main(). Output is JSON (indent 1) with a "params" block; a one-line JSON summary is printed.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

BATCH = 16
SAVE_EVERY = 50  # write the partial output every N new entries so an interrupted run can resume


# ---------------------------------------------------------------- pure functions

def select_frames(video_ms_list, every_ms=1000):
    """Sorted unique video_ms; keep the first, then each next one >= last kept + every_ms."""
    kept = []
    for ms in sorted(set(int(m) for m in video_ms_list)):
        if not kept or ms >= kept[-1] + every_ms:
            kept.append(ms)
    return kept


def boxes_to_records(xyxy, conf, cls_idx, names, conf_min):
    """Detections to [{cls, conf, x1, y1, x2, y2}]: cls is the class name, coordinates rounded to 0.1 px, conf to 1e-4.

    Boxes with conf < conf_min are dropped. names is a dict {idx: name} or a list indexed by class id.
    """
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    conf = np.asarray(conf, dtype=np.float64).reshape(-1)
    cls_idx = np.asarray(cls_idx).reshape(-1)
    out = []
    for box, c, k in zip(xyxy, conf, cls_idx):
        if c < conf_min:
            continue
        out.append({
            "cls": names[int(k)],
            "conf": round(float(c), 4),
            "x1": round(float(box[0]), 1),
            "y1": round(float(box[1]), 1),
            "x2": round(float(box[2]), 1),
            "y2": round(float(box[3]), 1),
        })
    return out


def scale_boxes(records, sx, sy):
    """New records with x1, x2 multiplied by sx and y1, y2 by sy; other fields are copied unchanged."""
    out = []
    for r in records:
        s = dict(r)
        s["x1"] = r["x1"] * sx
        s["x2"] = r["x2"] * sx
        s["y1"] = r["y1"] * sy
        s["y2"] = r["y2"] * sy
        out.append(s)
    return out


# ---------------------------------------------------------------- small I/O helpers (stdlib only)

def parse_size(text):
    """'1280x720' -> (1280, 720)."""
    try:
        w, h = text.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise ValueError(f"size must look like WxH, got {text!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"size must be positive, got {text!r}")
    return w, h


def read_detection_video_ms(tracks_csv):
    """video_ms of the rows with predicted == 0 (real detections) in a phone tracks.csv."""
    out = []
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if float(row["predicted"]) == 0:
                out.append(int(float(row["video_ms"])))
    return out


def read_img_size(lanes_csv):
    """(img_w, img_h) from the first data row of a phone lanes.csv."""
    with open(lanes_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            return int(float(row["img_w"])), int(float(row["img_h"]))
    raise ValueError(f"{lanes_csv} has no data rows")


def read_image_list(list_txt):
    """One image path per line; blank lines and lines starting with '#' are ignored."""
    paths = []
    with open(list_txt, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                paths.append(line)
    return paths


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    """Write via a temporary file so an interrupted run never leaves a truncated cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load_resume(out_path, params, keys):
    """Load an existing cache; refuse to mix it with a run whose params differ on `keys`."""
    out_path = Path(out_path)
    if not out_path.exists():
        return None
    with open(out_path, encoding="utf-8") as f:
        prev = json.load(f)
    old = prev.get("params", {})
    diff = {k: (old.get(k), params.get(k)) for k in keys if old.get(k) != params.get(k)}
    if diff:
        raise SystemExit(f"{out_path} was written with different params (old, new): {diff}. Use another --out.")
    return prev


# ---------------------------------------------------------------- modes

def _load_model(weights):
    from ultralytics import YOLO  # heavy import
    return YOLO(weights)


def _result_records(res, names, conf_min):
    b = res.boxes
    return boxes_to_records(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), names, conf_min)


def run_clip(args):
    import cv2  # heavy import

    run = Path(args.run)
    video_ms = select_frames(read_detection_video_ms(run / "tracks.csv"), args.every_ms)
    lanes = run / "lanes.csv"
    if lanes.exists():
        img_w, img_h = read_img_size(lanes)
    elif args.img_size:
        img_w, img_h = parse_size(args.img_size)
    else:
        raise SystemExit(f"{lanes} not found: pass --img-size WxH")

    params = {
        "mode": "clip", "run": str(args.run), "clip": str(args.clip), "weights": str(args.weights),
        "weights_sha256": sha256_file(args.weights), "imgsz": args.imgsz, "conf_min": args.conf_min,
        "every_ms": args.every_ms, "img_w": img_w, "img_h": img_h,
    }
    prev = load_resume(args.out, params, ["mode", "weights_sha256", "imgsz", "conf_min", "img_w", "img_h"])
    frames = list(prev["frames"]) if prev else []
    done = {f["video_ms"] for f in frames}
    todo = [ms for ms in video_ms if ms not in done]

    model = _load_model(args.weights)
    names = model.names
    cap = cv2.VideoCapture(str(args.clip))
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {args.clip}")
    read_failed = []
    new = 0
    try:
        for ms in todo:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
            ok, frame = cap.read()
            if not ok:
                read_failed.append(ms)
                continue
            frame = cv2.resize(frame, (img_w, img_h))
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf_min, verbose=False)[0]
            frames.append({"video_ms": ms, "img_w": img_w, "img_h": img_h,
                           "boxes": _result_records(res, names, args.conf_min)})
            new += 1
            if new % SAVE_EVERY == 0:
                write_json(args.out, {"params": params, "frames": sorted(frames, key=lambda f: f["video_ms"])})
    finally:
        cap.release()
    frames.sort(key=lambda f: f["video_ms"])
    write_json(args.out, {"params": params, "frames": frames})
    return {"mode": "clip", "out": str(args.out), "selected": len(video_ms), "already_done": len(done & set(video_ms)),
            "new": new, "read_failed": len(read_failed), "frames_total": len(frames),
            "boxes_total": sum(len(f["boxes"]) for f in frames)}


def run_images(args):
    paths = read_image_list(args.list)
    params = {
        "mode": "images", "list": str(args.list), "weights": str(args.weights),
        "weights_sha256": sha256_file(args.weights), "imgsz": args.imgsz, "conf_min": args.conf_min, "batch": BATCH,
    }
    prev = load_resume(args.out, params, ["mode", "weights_sha256", "imgsz", "conf_min"])
    images = list(prev["images"]) if prev else []
    done = {im["path"] for im in images}
    todo = [p for p in dict.fromkeys(paths) if p not in done]

    model = _load_model(args.weights)
    names = model.names
    new = 0
    last_saved = 0
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        results = model.predict(batch, imgsz=args.imgsz, conf=args.conf_min, batch=BATCH, verbose=False)
        for p, res in zip(batch, results):
            h, w = res.orig_shape[:2]
            images.append({"path": p, "w": int(w), "h": int(h), "boxes": _result_records(res, names, args.conf_min)})
            new += 1
        if new - last_saved >= SAVE_EVERY:
            write_json(args.out, {"params": params, "images": images})
            last_saved = new
    write_json(args.out, {"params": params, "images": images})
    return {"mode": "images", "out": str(args.out), "listed": len(paths), "already_done": len(paths) - len(todo),
            "new": new, "images_total": len(images), "boxes_total": sum(len(im["boxes"]) for im in images)}


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("clip", help="teacher boxes on frames of an A73 clip, sized like the phone bitmap")
    c.add_argument("--run", required=True, help="phone run dir containing tracks.csv (and lanes.csv)")
    c.add_argument("--clip", required=True, help="source mp4")
    c.add_argument("--weights", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--every-ms", type=int, default=1000)
    c.add_argument("--imgsz", type=int, default=960)
    c.add_argument("--conf-min", type=float, default=0.05)
    c.add_argument("--img-size", default=None, help="WxH, required only when the run has no lanes.csv")

    i = sub.add_parser("images", help="teacher boxes on a list of still images")
    i.add_argument("--list", required=True, help="text file, one image path per line")
    i.add_argument("--weights", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--imgsz", type=int, default=960)
    i.add_argument("--conf-min", type=float, default=0.001)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run_clip(args) if args.mode == "clip" else run_images(args)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
