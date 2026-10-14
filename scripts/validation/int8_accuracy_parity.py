#!/usr/bin/env python3
"""Int8 accuracy parity: prepare BDD sample, PC replica, compare vs device (gates A–D).

Protocol: configs/validation/int8_accuracy_parity_protocol_v1.json.
Offline research analysis; not a real-vehicle safety system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
PROTO_ROOT = HERE.parents[2]
NOTE = "offline research analysis; not a real-vehicle safety system"
PROTOCOL_DEFAULT = PROTO_ROOT / "configs/validation/int8_accuracy_parity_protocol_v1.json"
CONF_CURVE = 0.001
CONF_OP = 0.30
IOU_NMS = 0.50
MAX_BOXES = 300
IMGSZ = 320
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 0

# Ensure sibling imports work when run as a script
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def deterministic_sample(candidates: list[str], n: int, seed: int) -> list[str]:
    ids = sorted(candidates)
    if not ids:
        return []
    take = min(int(n), len(ids))
    if take <= 0:
        return []
    if take == len(ids):
        return ids
    rng = np.random.default_rng(int(seed))
    chosen_idx = rng.choice(len(ids), size=take, replace=False)
    return sorted(ids[int(i)] for i in chosen_idx)


def flat_id(rel: str) -> str:
    stem = Path(rel).stem
    parent = str(Path(rel).parent).replace("\\", "/").strip(".")
    if not parent or parent == ".":
        return stem
    return parent.replace("/", "__") + "__" + stem


def run_prepare(args) -> dict:
    bdd = Path(args.bdd_images)
    exclude: set[str] = set()
    if args.exclude:
        ex = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
        if isinstance(ex, dict):
            exclude = {str(v) for v in ex.values()} | {str(k) for k in ex.keys()}
        elif isinstance(ex, list):
            exclude = {str(x) for x in ex}
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(p for p in bdd.rglob("*") if p.suffix.lower() in exts)
    rels = []
    for p in files:
        rel = str(p.relative_to(bdd)).replace("\\", "/")
        fid = flat_id(rel)
        if rel in exclude or fid in exclude or Path(rel).stem in exclude:
            continue
        rels.append(rel)
    selected = deterministic_sample(rels, int(args.n), int(args.seed))
    out = Path(args.out)
    img_dir = out / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    items = []
    sample_ids = {}
    for rel in selected:
        src = bdd / rel
        fid = flat_id(rel)
        ext = Path(rel).suffix
        dest_rel = f"img/{fid}{ext}"
        shutil.copy2(src, out / dest_rel)
        sample_ids[fid] = rel
        items.append({"id": fid, "file": dest_rel, "tasks": ["object"]})
    manifest = {
        "schema": "phone-bench-int8-accuracy-manifest-v1",
        "task": "object",
        "conf": CONF_CURVE,
        "nms_iou": IOU_NMS,
        "max_boxes": MAX_BOXES,
        "seed": int(args.seed),
        "n": len(items),
        "exclude": str(args.exclude) if args.exclude else None,
        "items": items,
        "note": NOTE,
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "sample_ids.json", sample_ids)
    return manifest


def _dets_to_arrays(dets, max_boxes: int = MAX_BOXES):
    dets = sorted(dets, key=lambda d: d.score, reverse=True)[:max_boxes]
    if not dets:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64)
    scores = np.array([d.score for d in dets], dtype=np.float64)
    cls = np.array([d.class_id for d in dets], dtype=np.int64)
    return boxes, scores, cls


def _load_gt_yolo(label_path: Path, w: int, h: int):
    from object_common import yolo_label_to_xyxy

    boxes = []
    cls = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parsed = yolo_label_to_xyxy(line, w, h)
            if parsed is None:
                continue
            c, xyxy = parsed
            boxes.append(xyxy)
            cls.append(c)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float64), np.asarray(cls, dtype=np.int64)


def run_replica(args) -> dict:
    import cv2
    from adas_baselines.app.phone_yolo import (
        CURVE_CONF,
        DEFAULT_IOU,
        ap_per_class_coco,
        decode_and_nms,
        letterbox_meta,
        precision_recall_at_conf,
    )
    from eval_kitti_cross_domain import predict_onnx
    from eval_yolo_onnx_bdd import letterbox_nchw_cv2

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    root = Path(args.manifest).parent
    names = list(args.class_names.split(",")) if args.class_names else None
    if names is None:
        # BDD 10-class default used by phone YOLO
        names = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
    labels_dir = Path(args.labels) if args.labels else None

    def run_model(onnx_path: Path, tag: str) -> dict:
        # reset cached session
        if hasattr(predict_onnx, "_sess"):
            predict_onnx._sess = None
            predict_onnx._path = None
        pred_boxes, pred_scores, pred_cls = [], [], []
        gt_boxes, gt_cls = [], []
        per_image = []
        for item in manifest["items"]:
            img_path = root / item["file"]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            dets = predict_onnx(
                onnx_path,
                bgr,
                names,
                imgsz=IMGSZ,
                conf_thresh=CONF_CURVE,
                iou_thresh=IOU_NMS,
            )
            dets = sorted(dets, key=lambda d: d.score, reverse=True)[:MAX_BOXES]
            pb, ps, pc = _dets_to_arrays(dets)
            pred_boxes.append(pb)
            pred_scores.append(ps)
            pred_cls.append(pc)
            if labels_dir is not None:
                gb, gc = _load_gt_yolo(labels_dir / f"{Path(item['file']).stem}.txt", w, h)
            else:
                gb = np.zeros((0, 4), dtype=np.float64)
                gc = np.zeros((0,), dtype=np.int64)
            gt_boxes.append(gb)
            gt_cls.append(gc)
            per_image.append({
                "id": item["id"],
                "boxes": [
                    {"x1": float(d.x1), "y1": float(d.y1), "x2": float(d.x2), "y2": float(d.y2),
                     "score": float(d.score), "cls": d.class_name, "class_id": int(d.class_id)}
                    for d in dets
                ],
            })
        class_ids = list(range(len(names)))
        metrics = ap_per_class_coco(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, class_ids)
        opr = precision_recall_at_conf(
            pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, conf=CONF_OP, iou_thr=0.50
        )
        return {
            "tag": tag,
            "onnx": str(onnx_path),
            "onnx_sha256": sha256_file(onnx_path),
            "mAP50": metrics["mAP50"],
            "mAP50_95": metrics["mAP50_95"],
            "operating_point": opr,
            "items": per_image,
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "pred_cls": pred_cls,
            "gt_boxes": gt_boxes,
            "gt_cls": gt_cls,
            "class_names": names,
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for flag, tag in ((args.onnx_int8, "pc_int8"), (args.onnx_fp32, "pc_fp32")):
        if not flag:
            continue
        raw = run_model(Path(flag), tag)
        # drop heavy arrays from saved json
        saved = {k: v for k, v in raw.items() if k not in ("pred_boxes", "pred_scores", "pred_cls", "gt_boxes", "gt_cls")}
        write_json(out / f"{tag}.json", saved)
        results[tag] = raw
    # stash arrays for compare if same process — also write a compact pointer
    write_json(out / "replica_index.json", {"tags": list(results.keys()), "note": NOTE})
    return {k: {"mAP50": v["mAP50"], "mAP50_95": v["mAP50_95"]} for k, v in results.items()}


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return 0.0 if uni <= 0 else float(inter / uni)


def detection_agreement(
    ref_items: list[dict],
    other_items: list[dict],
    *,
    conf: float = CONF_OP,
    iou_thr: float = 0.5,
) -> dict:
    """Fraction of ref boxes (conf>=thr) that have a same-class other box with IoU>=thr."""
    other_by_id = {it["id"]: it for it in other_items}
    matched = 0
    total = 0
    for rit in ref_items:
        oit = other_by_id.get(rit["id"])
        if oit is None:
            continue
        others = [b for b in oit.get("boxes") or [] if float(b.get("score", 0)) >= conf]
        used = [False] * len(others)
        for rb in rit.get("boxes") or []:
            if float(rb.get("score", 0)) < conf:
                continue
            total += 1
            ra = np.array([rb["x1"], rb["y1"], rb["x2"], rb["y2"]], float)
            best_j, best_iou = -1, -1.0
            for j, ob in enumerate(others):
                if used[j]:
                    continue
                if str(ob.get("cls")) != str(rb.get("cls")):
                    continue
                oa = np.array([ob["x1"], ob["y1"], ob["x2"], ob["y2"]], float)
                iou = box_iou_xyxy(ra, oa)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= iou_thr:
                used[best_j] = True
                matched += 1
    return {
        "matched": matched,
        "total_ref": total,
        "rate": float(matched / total) if total else 1.0,
    }


def identity_iou09(ref_items: list[dict], other_items: list[dict], conf: float = CONF_OP) -> dict:
    return detection_agreement(ref_items, other_items, conf=conf, iou_thr=0.9)


_BOOT_DATA = None


def _boot_one(idx) -> tuple[float, float]:
    from adas_baselines.app.phone_yolo import ap_per_class_coco

    (d_boxes, d_scores, d_cls), (p_boxes, p_scores, p_cls), (g_boxes, g_cls), class_ids = _BOOT_DATA

    def take(arrs):
        return [arrs[int(i)] for i in idx]

    md = ap_per_class_coco(take(d_boxes), take(d_scores), take(d_cls), take(g_boxes), take(g_cls), class_ids)
    mp = ap_per_class_coco(take(p_boxes), take(p_scores), take(p_cls), take(g_boxes), take(g_cls), class_ids)
    return md["mAP50"] - mp["mAP50"], md["mAP50_95"] - mp["mAP50_95"]


def bootstrap_map_diffs(
    device_pred: tuple,
    pc_pred: tuple,
    gt: tuple,
    class_ids: list[int],
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    from adas_baselines.app.phone_yolo import ap_per_class_coco

    g_boxes, _ = gt
    n_img = len(g_boxes)
    rng = np.random.default_rng(seed)
    # resample indices drawn sequentially from one generator (same draws as a serial loop), evaluated in parallel
    idx_list = [rng.integers(0, n_img, size=n_img) for _ in range(n)]
    global _BOOT_DATA
    _BOOT_DATA = (device_pred, pc_pred, gt, class_ids)
    workers = max(1, min(int(os.environ.get("BOOT_WORKERS", os.cpu_count() or 1)), 16))
    pairs = None
    if workers > 1 and n > 1:
        import multiprocessing as mp_
        import pickle

        try:
            with mp_.get_context("fork").Pool(workers) as pool:
                pairs = pool.map(_boot_one, idx_list, chunksize=max(1, n // (workers * 4)))
        except (pickle.PicklingError, AttributeError, ValueError):
            # PicklingError/AttributeError: module loaded under another name (tests).
            # ValueError: fork context unavailable (Windows) -> serial.
            pairs = None
    if pairs is None:
        pairs = [_boot_one(ix) for ix in idx_list]
    diffs50 = [a for a, _ in pairs]
    diffs95 = [b for _, b in pairs]
    a50 = np.asarray(diffs50)
    a95 = np.asarray(diffs95)
    return {
        "n": n,
        "seed": seed,
        "mAP50_diff": {"mean": float(a50.mean()), "p2_5": float(np.percentile(a50, 2.5)), "p97_5": float(np.percentile(a50, 97.5))},
        "mAP50_95_diff": {"mean": float(a95.mean()), "p2_5": float(np.percentile(a95, 2.5)), "p97_5": float(np.percentile(a95, 97.5))},
    }


def _items_to_pred_arrays(items: list[dict], class_names: list[str]):
    name_to_id = {n: i for i, n in enumerate(class_names)}
    boxes, scores, cls = [], [], []
    for it in items:
        dets = [b for b in it.get("boxes") or []]
        if not dets:
            boxes.append(np.zeros((0, 4), float))
            scores.append(np.zeros((0,), float))
            cls.append(np.zeros((0,), np.int64))
            continue
        boxes.append(np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in dets], float))
        scores.append(np.array([b["score"] for b in dets], float))
        cls.append(np.array([int(b.get("class_id", name_to_id.get(str(b.get("cls")), -1))) for b in dets], np.int64))
    return boxes, scores, cls


def run_compare(args) -> dict:
    from adas_baselines.app.phone_yolo import ap_per_class_coco, precision_recall_at_conf

    proto = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    phone = json.loads(Path(args.phone).read_text(encoding="utf-8"))
    pc_int8 = json.loads(Path(args.pc_int8).read_text(encoding="utf-8"))
    pc_fp32 = json.loads(Path(args.pc_fp32).read_text(encoding="utf-8")) if args.pc_fp32 else None

    phone_items = phone.get("items") or phone.get("results") or []
    # the app bench nests detections under item["object"]["boxes"]; flatten to the replica schema
    phone_items = [
        {**it, "boxes": (it.get("object") or {}).get("boxes", [])} if "boxes" not in it and "object" in it else it
        for it in phone_items
    ]
    pc8_items = pc_int8.get("items") or []
    names = list(pc_int8.get("class_names") or phone.get("class_names") or [])
    if not names:
        names = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]

    # Prefer metrics already in replica files; recompute from boxes if GT provided
    m_device = {
        "mAP50": float(phone.get("mAP50")) if phone.get("mAP50") is not None else None,
        "mAP50_95": float(phone.get("mAP50_95")) if phone.get("mAP50_95") is not None else None,
        "operating_point": phone.get("operating_point"),
    }
    m_pc8 = {
        "mAP50": float(pc_int8["mAP50"]),
        "mAP50_95": float(pc_int8["mAP50_95"]),
        "operating_point": pc_int8.get("operating_point"),
    }
    m_pc32 = None
    if pc_fp32 is not None:
        m_pc32 = {
            "mAP50": float(pc_fp32["mAP50"]),
            "mAP50_95": float(pc_fp32["mAP50_95"]),
            "operating_point": pc_fp32.get("operating_point"),
        }

    # If phone lacks mAP but labels exist, compute
    if m_device["mAP50"] is None and args.labels:
        import cv2

        root = Path(args.manifest).parent if args.manifest else Path(args.phone).parent
        manifest_items = phone_items
        d_boxes, d_scores, d_cls = _items_to_pred_arrays(manifest_items, names)
        p_boxes, p_scores, p_cls = _items_to_pred_arrays(pc8_items, names)
        g_boxes, g_cls = [], []
        labels_dir = Path(args.labels)
        for it in manifest_items:
            img_path = root / (it.get("file") or f"img/{it['id']}.jpg")
            if not img_path.is_file():
                # try any extension
                hits = list((root / "img").glob(f"{it['id']}.*")) if (root / "img").is_dir() else []
                img_path = hits[0] if hits else img_path
            if img_path.is_file():
                im = cv2.imread(str(img_path))
                h, w = im.shape[:2]
            else:
                w = h = 1280
            gb, gc = _load_gt_yolo(labels_dir / f"{it['id']}.txt", w, h)
            g_boxes.append(gb)
            g_cls.append(gc)
        class_ids = list(range(len(names)))
        md = ap_per_class_coco(d_boxes, d_scores, d_cls, g_boxes, g_cls, class_ids)
        m_device = {
            "mAP50": md["mAP50"],
            "mAP50_95": md["mAP50_95"],
            "operating_point": precision_recall_at_conf(
                d_boxes, d_scores, d_cls, g_boxes, g_cls, conf=CONF_OP, iou_thr=0.50
            ),
        }
        boot = bootstrap_map_diffs(
            (d_boxes, d_scores, d_cls),
            (p_boxes, p_scores, p_cls),
            (g_boxes, g_cls),
            class_ids,
            n=int(os.environ.get("BOOT_N", BOOTSTRAP_N)),
        )
    else:
        boot = {
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
            "mAP50_diff": {"mean": None, "p2_5": None, "p97_5": None},
            "mAP50_95_diff": {"mean": None, "p2_5": None, "p97_5": None},
            "note": "bootstrap requires --labels to rebuild per-image arrays; skipped",
        }

    agree = detection_agreement(pc8_items, phone_items, conf=CONF_OP, iou_thr=0.5)
    ident = identity_iou09(pc8_items, phone_items, conf=CONF_OP)

    def _op(m):
        return (m or {}).get("operating_point") or {}

    gates = {
        "A_map_equivalence": {
            "pass": (
                m_device["mAP50"] is not None
                and abs(m_device["mAP50"] - m_pc8["mAP50"]) <= 0.01
                and abs(m_device["mAP50_95"] - m_pc8["mAP50_95"]) <= 0.01
            ),
            "device": m_device,
            "pc_int8": m_pc8,
            "rule": proto["gates"]["A_map_equivalence"],
        },
        "B_vs_fp32": {
            "pass": (
                m_pc32 is not None
                and m_device["mAP50"] is not None
                and m_device["mAP50"] >= m_pc32["mAP50"] - 0.03
            ),
            "device_mAP50": m_device["mAP50"],
            "pc_fp32_mAP50": None if m_pc32 is None else m_pc32["mAP50"],
            "rule": proto["gates"]["B_vs_fp32"],
        },
        "C_operating_point": {
            "pass": (
                _op(m_device).get("precision") is not None
                and _op(m_pc8).get("precision") is not None
                and abs(float(_op(m_device)["precision"]) - float(_op(m_pc8)["precision"])) <= 0.02
                and abs(float(_op(m_device)["recall"]) - float(_op(m_pc8)["recall"])) <= 0.02
            ),
            "device": _op(m_device),
            "pc_int8": _op(m_pc8),
            "rule": proto["gates"]["C_operating_point"],
        },
        "D_detection_agreement": {
            "pass": agree["rate"] >= 0.95,
            "rate": agree["rate"],
            "detail": agree,
            "rule": proto["gates"]["D_detection_agreement"],
        },
    }
    payload = {
        "schema": "int8-accuracy-parity-v1",
        "protocol": str(args.protocol),
        "protocol_sha256": sha256_file(Path(args.protocol)),
        "device_int8": m_device,
        "pc_int8": m_pc8,
        "pc_fp32": m_pc32,
        "bootstrap": boot,
        "detection_agreement_iou50": agree,
        "identity_iou09": ident,
        "gates": gates,
        "overall_pass": all(bool(gates[k]["pass"]) for k in gates),
        "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "int8_accuracy_parity.json", payload)
    lines = [
        "# Int8 accuracy parity",
        "",
        f"Overall: **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        "",
    ]
    for k, g in gates.items():
        lines.append(f"- **{k}**: {'PASS' if g['pass'] else 'FAIL'}")
    lines += ["", f"_{NOTE}_", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="sample BDD images into a phone bench object pack")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--exclude", default=None, help="validation v1 sample_ids.json")
    p.add_argument("--bdd-images", required=True)
    p.add_argument("--out", required=True)

    r = sub.add_parser("replica", help="PC ONNX replica (int8 and/or fp32)")
    r.add_argument("--manifest", required=True)
    r.add_argument("--onnx-int8", default=None)
    r.add_argument("--onnx-fp32", default=None)
    r.add_argument("--labels", default=None, help="YOLO labels dir aligned to image stems")
    r.add_argument("--class-names", default=None, help="comma-separated class names")
    r.add_argument("--out", required=True)

    c = sub.add_parser("compare", help="compare device results vs PC replica; gates A-D")
    c.add_argument("--phone", required=True, help="device results.json")
    c.add_argument("--pc-int8", required=True)
    c.add_argument("--pc-fp32", default=None)
    c.add_argument("--protocol", default=str(PROTOCOL_DEFAULT))
    c.add_argument("--labels", default=None)
    c.add_argument("--manifest", default=None)
    c.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        payload = run_prepare(args)
        print(json.dumps({"n": payload["n"], "out": args.out}))
        return 0
    if args.cmd == "replica":
        if not args.onnx_int8 and not args.onnx_fp32:
            raise SystemExit("replica requires --onnx-int8 and/or --onnx-fp32")
        payload = run_replica(args)
        print(json.dumps(payload, indent=2))
        return 0
    if args.cmd == "compare":
        payload = run_compare(args)
        print(json.dumps({"overall_pass": payload["overall_pass"], "gates": {k: v["pass"] for k, v in payload["gates"].items()}}))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
