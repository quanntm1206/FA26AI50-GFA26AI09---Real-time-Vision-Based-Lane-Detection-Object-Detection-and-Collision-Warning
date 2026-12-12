"""Object-detection fidelity of the phone model against a teacher (D1 YOLO, 7 classes): mAP50, P/R, per-class AP, recall per box-height bin.

Registered protocol: docs/reports/app/phone_vs_teacher_v1.json. Boxes are dicts {cls, conf, x1, y1, x2, y2} (the records written by
scripts/eval/teacher_cache.py). Matching is IoU >= 0.5, same class only, greedy by prediction confidence (descending), each ground-truth
box used once. AP is the VOC all-point interpolated AP over the predictions of all frames. P and R use predictions with conf >= 0.30.
The 95% CI is a percentile bootstrap (2000 resamples, seed 17) that resamples 60 s segments (A73 clip) or images (--pred-json mode).

Two CLI modes, same summary:

  clip (layer B): phone tracks.csv rows with predicted == 0 at the video_ms of each teacher frame (exact match) against pseudo-GT
  = teacher boxes with conf >= --teacher-conf:

    python scripts/eval/phone_vs_teacher_object.py --run <run dir> --teacher teacher_clip.json --out fidelity_clip.json --teacher-conf 0.5

  images (layer A, e.g. BDD100K val): two files in the images format of teacher_cache.py ({"images": [{"path", "w", "h", "boxes"}]});
  the ground truth may carry conf 1.0; images are paired by "path":

    python scripts/eval/phone_vs_teacher_object.py --pred-json pred_images.json --gt-json gt_images.json --out fidelity_images.json

Phone class names are mapped to the 7 teacher classes by name (case-insensitive); other names are ignored and counted in the output
("unmapped_phone_classes"). The pure functions need numpy only.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
IOU_THR = 0.5
CONF_OP = 0.30
SEG_MS = 60000
BOOT_N = 2000
BOOT_SEED = 17
HEIGHT_BINS = ("<32", "32-96", ">96")


# ---------------------------------------------------------------- pure functions

def iou(a, b):
    """IoU of two boxes given as (x1, y1, x2, y2). 0.0 when the union is empty."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _xyxy(b):
    return (b["x1"], b["y1"], b["x2"], b["y2"])


def _conf(b):
    return float(b.get("conf", 1.0))


def match(pred, gt, iou_thr=0.5):
    """Greedy matching of one frame. pred and gt are lists of box dicts.

    Predictions are visited by conf descending (ties: list order). Each takes the unmatched ground-truth box of the same class
    with the highest IoU, if that IoU >= iou_thr. Returns [(pred_idx, gt_idx)] in visiting order.
    """
    order = sorted(range(len(pred)), key=lambda i: -_conf(pred[i]))
    used = set()
    pairs = []
    for i in order:
        best, best_iou = None, iou_thr
        for j, g in enumerate(gt):
            if j in used or g["cls"] != pred[i]["cls"]:
                continue
            v = iou(_xyxy(pred[i]), _xyxy(g))
            if v >= best_iou and (best is None or v > best_iou):
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def _aligned(preds_by_frame, gts_by_frame):
    """[(pred boxes, gt boxes)] per frame. Dicts are paired by key (a missing side is empty), sequences by position."""
    if isinstance(preds_by_frame, dict) or isinstance(gts_by_frame, dict):
        if not (isinstance(preds_by_frame, dict) and isinstance(gts_by_frame, dict)):
            raise ValueError("preds_by_frame and gts_by_frame must both be dicts or both be sequences")
        keys = list(gts_by_frame) + [k for k in preds_by_frame if k not in gts_by_frame]
        return [(preds_by_frame.get(k, []), gts_by_frame.get(k, [])) for k in keys]
    if len(preds_by_frame) != len(gts_by_frame):
        raise ValueError(f"{len(preds_by_frame)} prediction frames vs {len(gts_by_frame)} ground-truth frames")
    return list(zip(preds_by_frame, gts_by_frame))


def _frame_stats(preds, gts, classes, iou_thr=0.5):
    """Match one frame on `classes` only. Returns (preds, gts, tp flag per pred, matched pred conf per gt (-inf if missed)).

    Matching is greedy in conf order and a prediction only competes for ground truth of its own class, so one pass over the
    frame equals one pass per class, and the matches among predictions with conf >= t do not depend on lower-conf predictions.
    """
    cs = set(classes)
    p = [b for b in preds if b["cls"] in cs]
    g = [b for b in gts if b["cls"] in cs]
    tp = np.zeros(len(p), dtype=bool)
    gt_conf = np.full(len(g), -np.inf)
    for pi, gi in match(p, g, iou_thr):
        tp[pi] = True
        gt_conf[gi] = _conf(p[pi])
    return p, g, tp, gt_conf


def _voc_ap(confs, tp, weights, n_gt, presorted=False):
    """VOC all-point interpolated AP. Entry k stands for weights[k] identical predictions (all TP or all FP).

    None when n_gt == 0; 0.0 when there is ground truth but no prediction.
    """
    if n_gt <= 0:
        return None
    confs = np.asarray(confs, dtype=np.float64)
    tp = np.asarray(tp, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    keep = weights > 0
    confs, tp, weights = confs[keep], tp[keep], weights[keep]
    if confs.size == 0:
        return 0.0
    if not presorted:
        order = np.argsort(-confs, kind="stable")
        tp, weights = tp[order], weights[order]
    tpc = np.cumsum(weights * tp)
    fpc = np.cumsum(weights * (1.0 - tp))
    denom = tpc + fpc
    prec = np.divide(tpc, denom, out=np.zeros_like(tpc), where=denom > 0)
    mrec = np.concatenate(([0.0], tpc / n_gt, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap50(preds_by_frame, gts_by_frame, cls):
    """VOC all-point AP at IoU 0.5 for one class over all frames. None when the class has no ground truth."""
    confs, tps, n_gt = [], [], 0
    for preds, gts in _aligned(preds_by_frame, gts_by_frame):
        p, g, tp, _ = _frame_stats(preds, gts, [cls])
        confs.extend(_conf(b) for b in p)
        tps.extend(tp.tolist())
        n_gt += len(g)
    return _voc_ap(np.array(confs), np.array(tps), np.ones(len(confs)), n_gt)


def _height_bin(h):
    if h < 32:
        return "<32"
    if h <= 96:
        return "32-96"
    return ">96"


def summarize(preds_by_frame, gts_by_frame, classes, conf_op=0.30):
    """Metrics of predictions against ground truth.

    mAP50: mean AP50 over the classes that have ground truth (None if none). AP50, P, R, n_gt: dicts per class (None where undefined).
    P and R use predictions with conf >= conf_op; P_all and R_all pool the classes. height_bins: per ground-truth box height in px
    ("<32": h < 32, "32-96": 32 <= h <= 96, ">96": h > 96) the number of ground-truth boxes and the recall at conf_op.
    """
    classes = list(classes)
    confs = {c: [] for c in classes}
    tps = {c: [] for c in classes}
    n_gt = {c: 0 for c in classes}
    n_pred_op = {c: 0 for c in classes}
    tp_op = {c: 0 for c in classes}
    bins = {b: [0, 0] for b in HEIGHT_BINS}  # [n_gt, hits at conf_op]
    for preds, gts in _aligned(preds_by_frame, gts_by_frame):
        p, g, tp, gt_conf = _frame_stats(preds, gts, classes)
        for i, b in enumerate(p):
            c = _conf(b)
            confs[b["cls"]].append(c)
            tps[b["cls"]].append(bool(tp[i]))
            if c >= conf_op:
                n_pred_op[b["cls"]] += 1
                tp_op[b["cls"]] += int(tp[i])
        for j, b in enumerate(g):
            n_gt[b["cls"]] += 1
            cell = bins[_height_bin(b["y2"] - b["y1"])]
            cell[0] += 1
            cell[1] += int(gt_conf[j] >= conf_op)

    ap = {c: _voc_ap(np.array(confs[c]), np.array(tps[c]), np.ones(len(confs[c])), n_gt[c]) for c in classes}
    have = [v for v in ap.values() if v is not None]
    hits = {c: tp_op[c] for c in classes}
    tot_pred, tot_tp, tot_gt = sum(n_pred_op.values()), sum(tp_op.values()), sum(n_gt.values())
    return {
        "mAP50": float(np.mean(have)) if have else None,
        "AP50": ap,
        "conf_op": conf_op,
        "P": {c: (hits[c] / n_pred_op[c] if n_pred_op[c] else None) for c in classes},
        "R": {c: (hits[c] / n_gt[c] if n_gt[c] else None) for c in classes},
        "P_all": tot_tp / tot_pred if tot_pred else None,
        "R_all": tot_tp / tot_gt if tot_gt else None,
        "n_gt": n_gt,
        "height_bins": {b: {"n_gt": bins[b][0], "recall": (bins[b][1] / bins[b][0] if bins[b][0] else None)} for b in HEIGHT_BINS},
    }


def segments(video_ms_list, seg_ms=60000):
    """Segment id per frame: video_ms // seg_ms."""
    return [int(int(ms) // seg_ms) for ms in video_ms_list]


def bootstrap_ci(per_frame_tuple_fn, frames, segs, n=2000, seed=17, classes=None, iou_thr=0.5):
    """95% percentile CI (2.5, 97.5) of mAP50, resampling segments with replacement.

    per_frame_tuple_fn(frame) -> (pred boxes, gt boxes). segs[i] is the segment id of frames[i]. classes defaults to the classes
    present in the ground truth; each resample averages the AP of the classes that have ground truth in that resample.
    Returns (None, None) when there is nothing to resample. Deterministic for a given seed.
    """
    frames, segs = list(frames), list(segs)
    if len(frames) != len(segs):
        raise ValueError(f"{len(frames)} frames vs {len(segs)} segment ids")
    tuples = [per_frame_tuple_fn(f) for f in frames]
    if classes is None:
        classes = sorted({g["cls"] for _, gts in tuples for g in gts})
    classes = list(classes)
    if not frames or not classes:
        return (None, None)

    seg_ids = sorted(set(segs))
    pos = {s: k for k, s in enumerate(seg_ids)}
    n_seg = len(seg_ids)
    # Matching does not depend on other frames, so it is done once; a resample only changes how often each entry counts.
    ent = {c: ([], [], []) for c in classes}  # conf, tp, segment index
    gt_seg = {c: np.zeros(n_seg) for c in classes}
    for (preds, gts), s in zip(tuples, segs):
        k = pos[s]
        p, g, tp, _ = _frame_stats(preds, gts, classes, iou_thr)
        for i, b in enumerate(p):
            e = ent[b["cls"]]
            e[0].append(_conf(b))
            e[1].append(float(tp[i]))
            e[2].append(k)
        for b in g:
            gt_seg[b["cls"]][k] += 1
    pre = {}
    for c in classes:
        cf, tp, sg = (np.array(x) for x in ent[c])
        order = np.argsort(-cf, kind="stable")
        pre[c] = (cf[order], tp[order], sg[order].astype(int))

    rng = np.random.default_rng(seed)
    vals = np.full(n, np.nan)
    for it in range(n):
        counts = np.bincount(rng.integers(0, n_seg, size=n_seg), minlength=n_seg).astype(np.float64)
        aps = []
        for c in classes:
            n_gt = int(counts @ gt_seg[c])
            if n_gt == 0:
                continue
            cf, tp, sg = pre[c]
            aps.append(_voc_ap(cf, tp, counts[sg], n_gt, presorted=True))
        if aps:
            vals[it] = np.mean(aps)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return (None, None)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


# ---------------------------------------------------------------- small I/O helpers (stdlib only)

def map_class(name):
    """Teacher class name for a phone/GT class name (case-insensitive, trimmed), or None."""
    key = str(name).strip().lower()
    return key if key in CLASSES else None


def map_boxes(boxes, unmapped):
    """Box dicts with a teacher class; the others are counted by original name in `unmapped` (a Counter)."""
    out = []
    for b in boxes:
        c = map_class(b["cls"])
        if c is None:
            unmapped[str(b["cls"])] += 1
            continue
        out.append({"cls": c, "conf": float(b.get("conf", 1.0)),
                    "x1": float(b["x1"]), "y1": float(b["y1"]), "x2": float(b["x2"]), "y2": float(b["y2"])})
    return out


def read_phone_detections(tracks_csv, wanted_ms):
    """{video_ms: [raw box dicts]} for the predicted == 0 rows of tracks.csv whose video_ms is in wanted_ms (exact match)."""
    wanted = set(wanted_ms)
    out = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if float(row["predicted"]) != 0:
                continue
            ms = int(round(float(row["video_ms"])))
            if ms not in wanted:
                continue
            out.setdefault(ms, []).append({"cls": row["cls"], "conf": float(row["conf"]), "x1": float(row["x1"]),
                                           "y1": float(row["y1"]), "x2": float(row["x2"]), "y2": float(row["y2"])})
    return out


def read_img_size(lanes_csv):
    """(img_w, img_h) from the first data row of a phone lanes.csv."""
    with open(lanes_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            return int(float(row["img_w"])), int(float(row["img_h"]))
    raise ValueError(f"{lanes_csv} has no data rows")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- modes

def _identity(x):
    return x


def evaluate_clip(run, teacher_json, teacher_conf):
    """Layer B: phone detections vs teacher pseudo-GT on the teacher frames. Returns (result dict, one-line summary)."""
    run = Path(run)
    teacher = load_json(teacher_json)
    t_frames = sorted(teacher["frames"], key=lambda f: f["video_ms"])
    if not t_frames:
        raise SystemExit(f"{teacher_json} has no frames")
    lanes = run / "lanes.csv"
    if lanes.exists():
        size = read_img_size(lanes)
        bad = sorted({(f["img_w"], f["img_h"]) for f in t_frames if "img_w" in f and (f["img_w"], f["img_h"]) != size})
        if bad:
            raise SystemExit(f"teacher frame size {bad} differs from the phone bitmap size {size} in {lanes}")

    ms_list = [int(f["video_ms"]) for f in t_frames]
    phone_raw = read_phone_detections(run / "tracks.csv", ms_list)
    unmapped_phone, unmapped_teacher = Counter(), Counter()
    frames = []
    n_pseudo = 0
    for f in t_frames:
        ms = int(f["video_ms"])
        pred = map_boxes(phone_raw.get(ms, []), unmapped_phone)
        gt = [b for b in map_boxes(f["boxes"], unmapped_teacher) if b["conf"] >= teacher_conf]
        n_pseudo += len(gt)
        frames.append((pred, gt))
    segs = segments(ms_list, SEG_MS)

    summary = summarize([p for p, _ in frames], [g for _, g in frames], CLASSES, CONF_OP)
    lo, hi = bootstrap_ci(_identity, frames, segs, BOOT_N, BOOT_SEED, classes=CLASSES)
    result = {
        "params": {"mode": "clip", "run": str(run), "teacher": str(teacher_json), "teacher_conf": teacher_conf,
                   "iou_thr": IOU_THR, "conf_op": CONF_OP, "classes": CLASSES, "seg_ms": SEG_MS,
                   "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED, "bootstrap_unit": "60 s segment"},
        "summary": summary,
        "mAP50_ci95": [lo, hi],
        "n_segments": len(set(segs)),
        "frames_used": len(frames),
        "frames_without_phone_rows": sum(1 for ms in ms_list if ms not in phone_raw),
        "pseudo_gt_boxes": n_pseudo,
        "unmapped_phone_classes": dict(unmapped_phone),
        "unmapped_gt_classes": dict(unmapped_teacher),
    }
    return result


def evaluate_images(pred_json, gt_json):
    """Layer A: predictions vs ground truth, both in the images format; paired by "path"; bootstrap over images."""
    pred = load_json(pred_json)
    gt = load_json(gt_json)
    pred_by_path = {im["path"]: im for im in pred["images"]}
    gt_images = gt["images"]
    missing = [im["path"] for im in gt_images if im["path"] not in pred_by_path]
    if missing:
        raise SystemExit(f"{len(missing)} ground-truth images have no entry in {pred_json}, e.g. {missing[:3]}")
    unmapped_pred, unmapped_gt = Counter(), Counter()
    frames = []
    for im in gt_images:
        frames.append((map_boxes(pred_by_path[im["path"]]["boxes"], unmapped_pred), map_boxes(im["boxes"], unmapped_gt)))
    segs = list(range(len(frames)))

    summary = summarize([p for p, _ in frames], [g for _, g in frames], CLASSES, CONF_OP)
    lo, hi = bootstrap_ci(_identity, frames, segs, BOOT_N, BOOT_SEED, classes=CLASSES)
    return {
        "params": {"mode": "images", "pred_json": str(pred_json), "gt_json": str(gt_json), "iou_thr": IOU_THR,
                   "conf_op": CONF_OP, "classes": CLASSES, "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED,
                   "bootstrap_unit": "image"},
        "summary": summary,
        "mAP50_ci95": [lo, hi],
        "images_used": len(frames),
        "pred_images_not_in_gt": len(pred_by_path) - len(gt_images),
        "unmapped_phone_classes": dict(unmapped_pred),
        "unmapped_gt_classes": dict(unmapped_gt),
    }


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="phone run dir with tracks.csv (and lanes.csv); clip mode")
    ap.add_argument("--teacher", help="teacher_cache.py clip json; clip mode")
    ap.add_argument("--teacher-conf", type=float, default=0.5, help="teacher boxes with conf >= this are pseudo-GT (clip mode)")
    ap.add_argument("--pred-json", help="predictions in the teacher_cache.py images format; images mode")
    ap.add_argument("--gt-json", help="ground truth in the images format (conf may be 1.0); images mode")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    images_mode = args.pred_json is not None or args.gt_json is not None
    clip_mode = args.run is not None or args.teacher is not None
    if images_mode == clip_mode:
        ap.error("give either --run and --teacher, or --pred-json and --gt-json")
    if images_mode:
        if not (args.pred_json and args.gt_json):
            ap.error("--pred-json and --gt-json go together")
        result = evaluate_images(args.pred_json, args.gt_json)
        n_key, n_val = "images_used", result["images_used"]
    else:
        if not (args.run and args.teacher):
            ap.error("--run and --teacher go together")
        result = evaluate_clip(args.run, args.teacher, args.teacher_conf)
        n_key, n_val = "frames_used", result["frames_used"]
    write_json(args.out, result)
    s = result["summary"]
    print(json.dumps({"mode": result["params"]["mode"], "out": str(args.out), "mAP50": s["mAP50"],
                      "mAP50_ci95": result["mAP50_ci95"], "P_all": s["P_all"], "R_all": s["R_all"], n_key: n_val,
                      "unmapped_phone_classes": result["unmapped_phone_classes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
