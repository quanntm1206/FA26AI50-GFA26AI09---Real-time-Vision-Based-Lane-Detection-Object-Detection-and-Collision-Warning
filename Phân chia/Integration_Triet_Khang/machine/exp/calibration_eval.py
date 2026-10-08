"""Detection confidence calibration: ECE + per-class temperature scaling (experiment tool)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BDD = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]
N_BINS = 15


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


def greedy_match_tp(gt, pred, *, iou_thr: float = 0.5):
    by_cls: dict[int, list] = {}
    for c, xyxy in gt:
        by_cls.setdefault(c, []).append(xyxy)
    used = {c: set() for c in by_cls}
    order = sorted(range(len(pred)), key=lambda i: -pred[i][2])
    matched = [0] * len(pred)
    for pi in order:
        cls, box, score = pred[pi]
        gts = by_cls.get(cls) or []
        if not gts:
            continue
        ious = _iou_mat(np.asarray([box], float), np.asarray(gts, float))[0]
        best, best_iou = -1, iou_thr
        for gi, v in enumerate(ious):
            if gi in used[cls]:
                continue
            if v >= best_iou:
                best_iou = float(v)
                best = gi
        if best >= 0:
            used[cls].add(best)
            matched[pi] = 1
    return [(cls, float(score), int(tp)) for (cls, _b, score), tp in zip(pred, matched)]


def expected_calibration_error(scores, tps, n_bins: int = N_BINS) -> float:
    scores = np.asarray(scores, float)
    tps = np.asarray(tps, float)
    if len(scores) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(scores)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores <= hi) if i == n_bins - 1 else (scores >= lo) & (scores < hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(tps[mask].mean()) - float(scores[mask].mean()))
    return float(ece)


def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return np.log(p) - np.log(1.0 - p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def apply_temperature(scores, T: float):
    return sigmoid(logit(scores) / float(T))


def fit_temperature(scores, tps, *, grid: int = 200) -> float:
    scores = np.asarray(scores, float)
    tps = np.asarray(tps, float)
    if len(scores) == 0:
        return 1.0
    best_T, best_nll = 1.0, float("inf")
    for T in np.geomspace(0.05, 20.0, grid):
        p = np.clip(apply_temperature(scores, T), 1e-6, 1 - 1e-6)
        nll = -np.mean(tps * np.log(p) + (1 - tps) * np.log(1 - p))
        if nll < best_nll:
            best_nll, best_T = float(nll), float(T)
    return best_T


def calibrate_per_class(dets):
    """dets: (image_index, class_id, score, tp). Fit T on even images; eval ECE on odd."""
    by_cls: dict[int, list] = {}
    for img_i, cls, score, tp in dets:
        by_cls.setdefault(cls, []).append((img_i, score, tp))
    out = {}
    for cls, rows in sorted(by_cls.items()):
        a = [(s, t) for i, s, t in rows if i % 2 == 0]
        b = [(s, t) for i, s, t in rows if i % 2 == 1]
        if not a or not b:
            a = [(s, t) for _, s, t in rows]
            b = a
        sa, ta = np.array([x[0] for x in a]), np.array([x[1] for x in a], float)
        sb, tb = np.array([x[0] for x in b]), np.array([x[1] for x in b], float)
        T = fit_temperature(sa, ta)
        ece_before = expected_calibration_error(sb, tb)
        ece_after = expected_calibration_error(apply_temperature(sb, T), tb)
        name = BDD[cls] if 0 <= cls < len(BDD) else str(cls)
        out[name] = {"T": round(T, 6), "ece_before_B": round(ece_before, 6),
                     "ece_after_B": round(ece_after, 6), "n": int(len(rows))}
    return out


def collect_detections_from_val(det_root, model, *, imgsz=960, conf=0.05):
    import cv2
    val_img = Path(det_root) / "images" / "val"
    val_lab = Path(det_root) / "labels" / "val"
    images = sorted(p for p in val_img.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    dets = []
    for img_i, img_p in enumerate(images):
        raw = np.fromfile(str(img_p), dtype=np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if im is None:
            continue
        h, w = im.shape[:2]
        lab_p = val_lab / (img_p.stem + ".txt")
        gt = []
        if lab_p.is_file():
            for line in lab_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(x) for x in parts[1:5])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                gt.append((cls, [x1, y1, x2, y2]))
        res = model.predict(im, imgsz=imgsz, conf=conf, half=True, verbose=False)[0]
        pred = []
        if res.boxes is not None and len(res.boxes):
            for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
                pred.append((int(k), [float(v) for v in box], float(c)))
        for cls, score, tp in greedy_match_tp(gt, pred):
            dets.append((img_i, cls, score, tp))
    return dets


def run_calibration(det_root, weights, out, *, imgsz=960, model=None, dets=None):
    dest = out / "calibration_v1.json"
    refuse_overwrite(dest)
    if dets is None:
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(weights))
        dets = collect_detections_from_val(det_root, model, imgsz=imgsz)
    report = calibrate_per_class(dets)
    out.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--det-root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    report = run_calibration(a.det_root, a.weights, a.out, imgsz=a.imgsz)
    print(json.dumps({"out": str(a.out / "calibration_v1.json"), "classes": list(report)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
