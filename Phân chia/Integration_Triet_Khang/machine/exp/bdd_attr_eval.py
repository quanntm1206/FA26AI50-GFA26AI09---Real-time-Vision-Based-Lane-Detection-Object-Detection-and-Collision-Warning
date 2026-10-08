"""BDD attribute-subset detection eval + optional height-bin recall (experiment tool)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BDD = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]
ATTR_KEYS = ("timeofday", "weather", "scene")
HEIGHT_BINS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, None))
MIN_IMAGES_DEFAULT = 200


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def _iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_bdd_labels(labels_json: Path) -> list[dict]:
    return json.loads(Path(labels_json).read_text(encoding="utf-8"))


def build_attr_subsets(
    frames: list[dict],
    det_root: Path,
    *,
    min_images: int = MIN_IMAGES_DEFAULT,
) -> tuple[dict[str, dict[str, list[str]]], int]:
    val_dir = Path(det_root) / "images" / "val"
    by_attr: dict[str, dict[str, list[str]]] = {k: defaultdict(list) for k in ATTR_KEYS}
    missing = 0
    for fr in frames:
        name = fr.get("name") or ""
        img = val_dir / name
        attrs = fr.get("attributes") or {}
        if not img.is_file():
            missing += 1
            continue
        path = str(img.resolve())
        for key in ATTR_KEYS:
            val = attrs.get(key)
            if val is None or val == "":
                continue
            by_attr[key][str(val)].append(path)
    subsets: dict[str, dict[str, list[str]]] = {}
    for key, values in by_attr.items():
        kept = {v: paths for v, paths in values.items() if len(paths) >= min_images}
        if kept:
            subsets[key] = kept
    return subsets, missing


def write_subset_yaml(det_root: Path, out_dir: Path, tag: str, image_paths: list[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / f"{tag}_images.txt"
    list_path.write_text(chr(10).join(image_paths) + chr(10), encoding="utf-8", newline=chr(10))
    yaml_path = out_dir / f"{tag}.yaml"
    names = "".join(f"  {i}: {n}" + chr(10) for i, n in enumerate(BDD))
    body = (
        f"path: {Path(det_root).resolve().as_posix()}" + chr(10)
        + "train: images/train" + chr(10)
        + f"val: {list_path.resolve().as_posix()}" + chr(10)
        + "names:" + chr(10)
        + names
    )
    yaml_path.write_text(body, encoding="utf-8", newline=chr(10))
    return yaml_path


def metrics_per_class(metrics, names: dict | None = None) -> dict[str, dict[str, float]]:
    box = getattr(metrics, "box", metrics)
    maps = np.asarray(getattr(box, "maps", []), dtype=float).reshape(-1)
    ap50 = getattr(box, "ap50", None)
    if ap50 is None:
        ap50 = getattr(box, "maps50", None)
    ap50_arr = np.asarray(ap50, dtype=float).reshape(-1) if ap50 is not None else np.zeros_like(maps)
    if names is None:
        names = {i: n for i, n in enumerate(BDD)}
    out = {}
    n = max(len(maps), len(ap50_arr))
    for i in range(n):
        label = names.get(i, BDD[i] if i < len(BDD) else str(i))
        out[label] = {
            "AP50-95": float(maps[i]) if i < len(maps) else 0.0,
            "AP50": float(ap50_arr[i]) if i < len(ap50_arr) else 0.0,
        }
    return out


def height_bin_label(lo: int, hi: int | None) -> str:
    return f"[{lo},{hi})" if hi is not None else f"[{lo},inf)"


def assign_height_bin(h: float) -> str:
    for lo, hi in HEIGHT_BINS:
        if hi is None:
            if h >= lo:
                return height_bin_label(lo, hi)
        elif lo <= h < hi:
            return height_bin_label(lo, hi)
    return height_bin_label(128, None)


def recall_by_height(
    gt_by_image: dict[str, list[tuple[int, list[float]]]],
    pred_by_image: dict[str, list[tuple[int, list[float], float]]],
    *,
    iou_thr: float = 0.5,
    conf_thr: float = 0.25,
) -> dict[str, dict[str, dict[str, float]]]:
    bins = [height_bin_label(lo, hi) for lo, hi in HEIGHT_BINS]
    tp = {c: {b: 0 for b in bins} for c in range(len(BDD))}
    n_gt = {c: {b: 0 for b in bins} for c in range(len(BDD))}
    for img, gts in gt_by_image.items():
        preds = [p for p in pred_by_image.get(img, []) if p[2] >= conf_thr]
        for cls in range(len(BDD)):
            g_cls = [(xyxy, assign_height_bin(xyxy[3] - xyxy[1])) for c, xyxy in gts if c == cls]
            if not g_cls:
                continue
            for _, hb in g_cls:
                n_gt[cls][hb] += 1
            p_cls = [xyxy for c, xyxy, _ in preds if c == cls]
            if not p_cls:
                continue
            g_boxes = np.asarray([g[0] for g in g_cls], float)
            ious = _iou_mat(g_boxes, np.asarray(p_cls, float))
            used_p: set[int] = set()
            order = sorted(range(len(g_cls)), key=lambda i: -(g_boxes[i, 3] - g_boxes[i, 1]))
            for gi in order:
                row = ious[gi]
                best = -1
                best_iou = iou_thr
                for pj, v in enumerate(row):
                    if pj in used_p:
                        continue
                    if v >= best_iou:
                        best_iou = float(v)
                        best = pj
                if best >= 0:
                    used_p.add(best)
                    tp[cls][g_cls[gi][1]] += 1
    out: dict[str, dict[str, dict[str, float]]] = {}
    for cls, name in enumerate(BDD):
        out[name] = {}
        for b in bins:
            n = n_gt[cls][b]
            out[name][b] = {
                "recall": (tp[cls][b] / n) if n else 0.0,
                "tp": tp[cls][b],
                "n_gt": n,
            }
    return out


def load_yolo_gt_labels(det_root: Path, image_names: list[str]) -> dict[str, list[tuple[int, list[float]]]]:
    out: dict[str, list[tuple[int, list[float]]]] = {}
    import cv2

    for name in image_names:
        img_p = Path(det_root) / "images" / "val" / name
        lab_p = Path(det_root) / "labels" / "val" / (Path(name).stem + ".txt")
        if not img_p.is_file():
            continue
        raw = np.fromfile(str(img_p), dtype=np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if im is None:
            continue
        h, w = im.shape[:2]
        boxes: list[tuple[int, list[float]]] = []
        if lab_p.is_file():
            for line in lab_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(x) for x in parts[1:5])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                boxes.append((cls, [x1, y1, x2, y2]))
        out[name] = boxes
    return out


def run_attr_eval(
    det_root: Path,
    labels_json: Path,
    weights: Path,
    out: Path,
    *,
    imgsz: int = 960,
    recall_by_height_flag: bool = False,
    min_images: int = MIN_IMAGES_DEFAULT,
    model=None,
) -> dict:
    refuse_overwrite(out / "attr_eval.json")
    frames = load_bdd_labels(labels_json)
    subsets, missing = build_attr_subsets(frames, det_root, min_images=min_images)
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(weights))
    names = getattr(model, "names", None) or {i: n for i, n in enumerate(BDD)}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    work = out / "subsets"
    results: dict = {"missing_images": missing, "subsets": {}, "min_images": min_images}
    for attr, values in subsets.items():
        results["subsets"][attr] = {}
        for val, paths in sorted(values.items()):
            safe = val.replace("/", "_").replace(" ", "_")
            tag = f"{attr}__{safe}"
            yaml_path = write_subset_yaml(det_root, work, tag, paths)
            metrics = model.val(data=str(yaml_path), imgsz=imgsz, half=True, batch=16, workers=2, verbose=False)
            results["subsets"][attr][val] = {
                "n_images": len(paths),
                "per_class": metrics_per_class(metrics, names),
            }
    if recall_by_height_flag:
        val_names = sorted(
            {fr["name"] for fr in frames if (Path(det_root) / "images" / "val" / fr["name"]).is_file()}
        )
        gt = load_yolo_gt_labels(det_root, val_names)
        pred_by: dict[str, list[tuple[int, list[float], float]]] = {}
        import cv2
        for name in val_names:
            img_p = Path(det_root) / "images" / "val" / name
            raw = np.fromfile(str(img_p), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if im is None:
                continue
            res = model.predict(im, imgsz=imgsz, conf=0.25, half=True, verbose=False)[0]
            preds: list[tuple[int, list[float], float]] = []
            if res.boxes is not None and len(res.boxes):
                for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
                    preds.append((int(k), [float(v) for v in box], float(c)))
            pred_by[name] = preds
        results["recall_by_height"] = recall_by_height(gt, pred_by)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "attr_eval.json"
    refuse_overwrite(dest)
    dest.write_text(json.dumps(results, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--det-root", type=Path, required=True)
    ap.add_argument("--labels-json", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recall-by-height", action="store_true")
    a = ap.parse_args(argv)
    summary = run_attr_eval(
        a.det_root, a.labels_json, a.weights, a.out,
        imgsz=a.imgsz, recall_by_height_flag=a.recall_by_height,
    )
    print(json.dumps({"out": str(a.out / "attr_eval.json"), "missing_images": summary["missing_images"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
