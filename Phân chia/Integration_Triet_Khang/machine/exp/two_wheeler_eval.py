"""Offline KITTI Cyclist recall for two_wheeler unions vs rider/vehicle boxes alone.

  python two_wheeler_eval.py --kitti K --tracks-dir D --sequences 0000 --out O
Reads exported track_frames JSONL under tracks-dir (kitti_tracks/<seq>.jsonl or <seq>.jsonl),
recomputes groups with TwoWheelerGrouper, writes O/two_wheeler_eval.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine")]
from track_tools import _iou, read_kitti_labels  # noqa: E402
from two_wheeler import TwoWheelerGrouper  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _resolve_jsonl(tracks_dir: Path, seq: str) -> Path:
    for cand in (
        tracks_dir / "kitti_tracks" / f"{seq}.jsonl",
        tracks_dir / f"{seq}.jsonl",
        tracks_dir / f"kitti_{seq}.jsonl",
    ):
        if cand.is_file():
            return cand
    raise SystemExit(f"no track jsonl for sequence {seq} under {tracks_dir}")


def _boxes_by_labels(dets: list[dict], labels: set[str]) -> list[list[float]]:
    return [d["bbox_xyxy_px"] for d in dets if d.get("label") in labels]


def _best_iou(gt_box: list[float], pred_boxes: list[list[float]]) -> float:
    if not pred_boxes:
        return 0.0
    m = _iou([gt_box], pred_boxes)
    return float(np.max(m)) if m.size else 0.0


def _count_overlap(gt_box: list[float], pred_boxes: list[list[float]], thr: float = 0.3) -> int:
    if not pred_boxes:
        return 0
    m = _iou([gt_box], pred_boxes)[0]
    return int(np.sum(m >= thr))


def evaluate_sequence(gt_path: Path, jsonl_path: Path) -> dict:
    gt = read_kitti_labels(gt_path)
    rows = _load_jsonl(jsonl_path)
    grouper = TwoWheelerGrouper()
    best = {"rider": [], "vehicle": [], "union": []}
    hit50 = {"rider": 0, "vehicle": 0, "union": 0}
    obj_ab = []
    obj_c = []
    n_gt = 0
    for row in rows:
        fi = int(row["source"]["frame_index"])
        dets = row["detections"]
        groups = grouper.group(dets, fi)
        riders = _boxes_by_labels(dets, {"rider"})
        vehicles = _boxes_by_labels(dets, {"motorcycle", "bicycle"})
        unions = [g["bbox_xyxy_px"] for g in groups]
        ab = riders + vehicles
        for item in gt.get(fi, []):
            _tid, label, box, trunc, occ = item[0], item[1], item[2], float(item[3]), int(item[4])
            if label != "Cyclist":
                continue
            h = box[3] - box[1]
            if trunc != 0 or occ > 2 or h < 25:
                continue
            n_gt += 1
            br = _best_iou(box, riders)
            bv = _best_iou(box, vehicles)
            bu = _best_iou(box, unions)
            best["rider"].append(br)
            best["vehicle"].append(bv)
            best["union"].append(bu)
            if br >= 0.5:
                hit50["rider"] += 1
            if bv >= 0.5:
                hit50["vehicle"] += 1
            if bu >= 0.5:
                hit50["union"] += 1
            obj_ab.append(_count_overlap(box, ab, 0.3))
            obj_c.append(_count_overlap(box, unions, 0.3))
    def _mean(xs):
        return None if not xs else round(sum(xs) / len(xs), 6)
    return {
        "n_gt_cyclist": n_gt,
        "best_iou_mean": {k: _mean(v) for k, v in best.items()},
        "recall_at_iou_0_5": {k: (None if n_gt == 0 else round(hit50[k] / n_gt, 6)) for k in hit50},
        "objects_per_gt_cyclist_mean": {
            "rider_and_vehicle": _mean(obj_ab),
            "two_wheeler_union": _mean(obj_c),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--tracks-dir", type=Path, required=True)
    ap.add_argument("--sequences", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    target = out / "two_wheeler_eval.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    per = {}
    for seq in a.sequences:
        jl = _resolve_jsonl(a.tracks_dir, seq)
        gt = a.kitti / "training" / "label_02" / f"{seq}.txt"
        if not gt.is_file():
            raise SystemExit(f"missing KITTI labels {gt}")
        per[seq] = evaluate_sequence(gt, jl)
    n = sum(v["n_gt_cyclist"] for v in per.values())
    def _agg(key_path):
        num = 0.0
        den = 0
        for v in per.values():
            ng = v["n_gt_cyclist"]
            cur = v
            for k in key_path:
                cur = cur[k]
            if cur is None or ng == 0:
                continue
            num += cur * ng
            den += ng
        return None if den == 0 else round(num / den, 6)
    doc = {
        "schema": "two-wheeler-eval-v1",
        "sequences": list(a.sequences),
        "n_gt_cyclist": n,
        "best_iou_mean": {
            "rider": _agg(["best_iou_mean", "rider"]),
            "vehicle": _agg(["best_iou_mean", "vehicle"]),
            "union": _agg(["best_iou_mean", "union"]),
        },
        "recall_at_iou_0_5": {
            "rider": _agg(["recall_at_iou_0_5", "rider"]),
            "vehicle": _agg(["recall_at_iou_0_5", "vehicle"]),
            "union": _agg(["recall_at_iou_0_5", "union"]),
        },
        "objects_per_gt_cyclist_mean": {
            "rider_and_vehicle": _agg(["objects_per_gt_cyclist_mean", "rider_and_vehicle"]),
            "two_wheeler_union": _agg(["objects_per_gt_cyclist_mean", "two_wheeler_union"]),
        },
        "per_sequence": per,
    }
    target.write_text(json.dumps(doc, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    print(json.dumps({"out": str(target), "n_gt_cyclist": n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
