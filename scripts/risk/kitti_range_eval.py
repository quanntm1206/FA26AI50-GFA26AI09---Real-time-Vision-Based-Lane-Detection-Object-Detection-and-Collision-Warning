"""Evaluate pipeline range / lead selection against KITTI Tracking labels (offline research).

Reads run JSONL under runtime/parallel/ and KITTI training/label_02 labels only when
invoked by the user - never open licensed datasets from agent sessions.

KITTI 3D box convention (camera frame: x right, y down, z forward):
  location (x, y, z) is the bottom centre of the box; dimensions are height h,
  width w, length l; rotation_y is yaw about the camera Y axis.
  Object-frame corner offsets before rotation (bottom four):
    x_obj = +/-l/2, y_obj = 0, z_obj = +/-w/2
  then R_y(ry) @ offsets + (x, y, z). GT longitudinal distance is the minimum
  camera-z among the four bottom corners; GT lateral is the box-centre camera x.

  python scripts/risk/kitti_range_eval.py --kitti-root <KITTI/Tracking> \
    --runs <run_dir>... --lead-mode hybrid --out <dir>
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import TextIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.safe_gap import (  # noqa: E402
    LeadHold,
    select_lead,
    select_lead_corridor,
    select_lead_hybrid,
    select_lead_hybrid_img,
)

NOTE = "offline research analysis; not a real-vehicle safety system"

KEEP_TYPES = frozenset({"Car", "Van", "Truck", "Pedestrian", "Cyclist", "Tram"})
LEAD_TYPES = frozenset({"Car", "Van", "Truck", "Cyclist", "Pedestrian"})
DIST_BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 80.0))
IOU_THRESH = 0.5
LEAD_LATERAL_M = 1.8

TRACK_FRAMES = ("track_frames.jsonl", "track_frames.jsonl.gz")
TRACK_RANGE = ("track_range_risk.jsonl", "track_range_risk.jsonl.gz")
CORRIDOR = ("corridor_frames.jsonl", "corridor_frames.jsonl.gz")
LANE_FRAMES = ("lane_frames.jsonl", "lane_frames.jsonl.gz")


def _open_text(path: Path) -> TextIO:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_run_file(run_dir: Path, basenames: tuple[str, ...]) -> Path:
    parallel = run_dir / "runtime" / "parallel"
    for name in basenames:
        p = parallel / name
        if p.is_file():
            return p
    raise SystemExit(f"missing {basenames} under {parallel}")


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 6) if xs else None


def mean_or_none(xs: list[float]) -> float | None:
    return round(float(np.mean(xs)), 6) if xs else None


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def parse_bbox(raw: object) -> tuple[float, float, float, float] | None:
    if isinstance(raw, dict):
        try:
            return (
                float(raw["xmin"]),
                float(raw["ymin"]),
                float(raw["xmax"]),
                float(raw["ymax"]),
            )
        except (KeyError, TypeError, ValueError):
            try:
                return (
                    float(raw["left"]),
                    float(raw["top"]),
                    float(raw["right"]),
                    float(raw["bottom"]),
                )
            except (KeyError, TypeError, ValueError):
                return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            return float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        except (TypeError, ValueError):
            return None
    return None


def bottom_corners_camera(
    h: float, w: float, l: float, x: float, y: float, z: float, ry: float,
) -> np.ndarray:
    """Return (4, 3) bottom corners in camera coordinates (KITTI convention)."""
    x_obj = np.array([l / 2.0, l / 2.0, -l / 2.0, -l / 2.0])
    y_obj = np.zeros(4)
    z_obj = np.array([w / 2.0, -w / 2.0, -w / 2.0, w / 2.0])
    c, s = math.cos(ry), math.sin(ry)
    x_c = c * x_obj + s * z_obj + x
    y_c = y_obj + y
    z_c = -s * x_obj + c * z_obj + z
    return np.column_stack([x_c, y_c, z_c])


def gt_longitudinal_m(h: float, w: float, l: float, x: float, y: float, z: float, ry: float) -> float:
    corners = bottom_corners_camera(h, w, l, x, y, z, ry)
    return float(np.min(corners[:, 2]))


def parse_kitti_label_line(line: str) -> dict | None:
    fields = line.split()
    if len(fields) < 15:
        raise ValueError(f"KITTI label row needs >=15 fields, got {len(fields)}")
    obj_type = fields[2]
    if obj_type == "DontCare" or obj_type not in KEEP_TYPES:
        return None
    truncated = float(fields[3])
    occluded = int(float(fields[4]))
    bbox = (float(fields[6]), float(fields[7]), float(fields[8]), float(fields[9]))
    h, w, l = float(fields[10]), float(fields[11]), float(fields[12])
    x, y, z = float(fields[13]), float(fields[14]), float(fields[15])
    ry = float(fields[16]) if len(fields) > 16 else 0.0
    long_m = gt_longitudinal_m(h, w, l, x, y, z, ry)
    return {
        "frame_index": int(fields[0]),
        "track_id": str(fields[1]),
        "type": obj_type,
        "truncated": truncated,
        "occluded": occluded,
        "bbox": bbox,
        "h": h,
        "w": w,
        "l": l,
        "x": x,
        "y": y,
        "z": z,
        "ry": ry,
        "gt_longitudinal_m": long_m,
        "gt_lateral_m": x,
    }


def load_kitti_labels(path: Path) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = parse_kitti_label_line(line)
            if row is not None:
                by_frame[row["frame_index"]].append(row)
    return by_frame


def match_greedy(
    preds: list[tuple[int, tuple[float, float, float, float]]],
    gts: list[tuple[int, tuple[float, float, float, float]]],
    iou_thresh: float = IOU_THRESH,
) -> dict[int, int]:
    """Greedy one-to-one match by descending IoU. Returns pred_idx -> gt_idx."""
    pairs: list[tuple[float, int, int]] = []
    for pi, pb in preds:
        for gi, gb in gts:
            iou = box_iou(pb, gb)
            if iou >= iou_thresh:
                pairs.append((iou, pi, gi))
    pairs.sort(key=lambda t: t[0], reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    out: dict[int, int] = {}
    for _iou, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        out[pi] = gi
    return out


def bin_key(dist_m: float) -> str | None:
    for lo, hi in DIST_BINS:
        if lo <= dist_m < hi:
            return f"[{int(lo)},{int(hi)})"
    return None


def empty_bin_stats() -> dict:
    return {
        "gt_objects": 0,
        "matched_with_range": 0,
        "coverage": None,
        "absrel": {"p50": None, "p95": None, "mean": None, "n": 0},
    }


def summarise_absrel(absrels: list[float], gt_n: int, matched_n: int) -> dict:
    return {
        "gt_objects": gt_n,
        "matched_with_range": matched_n,
        "coverage": round(matched_n / gt_n, 6) if gt_n else None,
        "absrel": {
            "p50": pct(absrels, 50),
            "p95": pct(absrels, 95),
            "mean": mean_or_none(absrels),
            "n": len(absrels),
        },
    }


def detection_bbox_index(frame_rec: dict) -> dict[str, tuple[float, float, float, float]]:
    out: dict[str, tuple[float, float, float, float]] = {}
    for det in frame_rec.get("detections") or []:
        tid = det.get("track_id")
        if tid is None:
            continue
        bb = parse_bbox(det.get("bbox_xyxy_px", det.get("bbox")))  # track-frame-v1 field name
        if bb is not None:
            out[str(tid)] = bb
    return out


def select_predicted_lead(
    records: list[dict],
    corridor: dict | None,
    t_ns: int,
    lead_mode: str,
    track_frame: dict | None = None,
    lane_frame: dict | None = None,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
) -> tuple[dict | None, list[str]]:
    if lead_mode == "same_lane":
        lead = select_lead(records, t_ns)
        return lead, (["LEAD_BY_LANE_RELATION"] if lead is not None else ["NO_LEAD"])
    if lead_mode == "corridor":
        return select_lead_corridor(records, corridor, t_ns)
    if lead_mode == "hybrid":
        return select_lead_hybrid(records, corridor, t_ns)
    if lead_mode == "hybrid_img":
        return select_lead_hybrid_img(
            records, corridor, track_frame, lane_frame, t_ns,
            margin_frac=margin_frac, corridor_max_m=corridor_max_m,
        )
    raise SystemExit(f"unknown lead mode: {lead_mode}")


def gt_lead_for_frame(gts: list[dict]) -> dict | None:
    best: dict | None = None
    best_z: float | None = None
    for g in gts:
        if g["type"] not in LEAD_TYPES:
            continue
        if g["z"] <= 0:
            continue
        if abs(g["gt_lateral_m"]) > LEAD_LATERAL_M:
            continue
        d = g["gt_longitudinal_m"]
        if d <= 0:
            continue
        if best_z is None or d < best_z:
            best = g
            best_z = d
    return best


def _frame_indices(track_frames: list[dict]) -> set[int]:
    out: set[int] = set()
    for fr in track_frames:
        src = fr.get("source") or {}
        if "frame_index" in src:
            out.add(int(src["frame_index"]))
    return out


def _index_run(
    track_frames: list[dict],
    track_risk: list[dict],
    corridor_frames: list[dict],
) -> tuple[dict[str, dict], dict[str, list[dict]], dict[str, dict]]:
    frames_by_id: dict[str, dict] = {}
    for fr in track_frames:
        fid = fr.get("frame_id")
        if fid is not None:
            frames_by_id[str(fid)] = fr
    risk_by_frame: dict[str, list[dict]] = defaultdict(list)
    for rec in track_risk:
        fid = rec.get("frame_id")
        if fid is not None:
            risk_by_frame[str(fid)].append(rec)
    corridor_by_frame: dict[str, dict] = {}
    for rec in corridor_frames:
        fid = rec.get("frame_id")
        if fid is not None:
            corridor_by_frame[str(fid)] = rec
    return frames_by_id, risk_by_frame, corridor_by_frame


def collect_sequence_metrics(
    seq_id: str,
    labels_by_frame: dict[int, list[dict]],
    track_frames: list[dict],
    track_risk: list[dict],
    corridor_frames: list[dict],
    lead_mode: str,
    lane_frames: list[dict] | None = None,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
    lead_hold_s: float = 0.0,
) -> dict:
    frames_by_id, risk_by_frame, corridor_by_frame = _index_run(
        track_frames, track_risk, corridor_frames,
    )
    lane_by_frame: dict[str, dict] = {}
    for fr in lane_frames or []:
        fid = fr.get("frame_id")
        if fid is not None:
            lane_by_frame[str(fid)] = fr
    holder = LeadHold(hold_s=float(lead_hold_s)) if float(lead_hold_s) > 0.0 else None
    absrels: list[float] = []
    gt_n = 0
    matched_n = 0
    bin_absrel: dict[str, list[float]] = {f"[{int(lo)},{int(hi)})": [] for lo, hi in DIST_BINS}
    bin_gt: dict[str, int] = {k: 0 for k in bin_absrel}
    bin_matched: dict[str, int] = {k: 0 for k in bin_absrel}
    lead_gt = 0
    lead_both = 0
    lead_id = 0
    lead_absrels: list[float] = []

    for fi in sorted(_frame_indices(track_frames)):
        fid = f"{seq_id}_{fi:06d}"
        gts = labels_by_frame.get(fi, [])
        eligible = [g for g in gts if g["truncated"] <= 1.0 and g["occluded"] <= 1]
        frame_rec = frames_by_id.get(fid)
        det_bbox = detection_bbox_index(frame_rec) if frame_rec else {}
        records = risk_by_frame.get(fid, [])

        pred_items: list[tuple[int, tuple[float, float, float, float]]] = []
        pred_meta: list[dict] = []
        for rec in records:
            tid = str(rec.get("track_id"))
            bb = det_bbox.get(tid)
            if bb is None:
                continue
            pred_items.append((len(pred_meta), bb))
            pred_meta.append(rec)
        gt_items = [(i, g["bbox"]) for i, g in enumerate(eligible)]
        matching = match_greedy(pred_items, gt_items)

        for gi, g in enumerate(eligible):
            gt_n += 1
            bk = bin_key(g["gt_longitudinal_m"])
            if bk is not None:
                bin_gt[bk] += 1
            matched_pred = None
            for pi, mgi in matching.items():
                if mgi == gi:
                    matched_pred = pred_meta[pi]
                    break
            if matched_pred is None:
                continue
            fused = matched_pred.get("fused") or {}
            rng = fused.get("range_longitudinal_m")
            if rng is None:
                continue
            try:
                pred_r = float(rng)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(pred_r) or g["gt_longitudinal_m"] <= 0:
                continue
            absrel = abs(pred_r - g["gt_longitudinal_m"]) / g["gt_longitudinal_m"]
            absrels.append(absrel)
            matched_n += 1
            if bk is not None:
                bin_matched[bk] += 1
                bin_absrel[bk].append(absrel)

        gt_lead = gt_lead_for_frame(gts)
        if gt_lead is not None:
            lead_gt += 1
            t_ns = 0
            if records:
                t_ns = max(int(r.get("timestamp_ns", 0)) for r in records)
            elif frame_rec and frame_rec.get("timestamp_ns") is not None:
                t_ns = int(frame_rec["timestamp_ns"])
            pred_lead, _ = select_predicted_lead(
                records, corridor_by_frame.get(fid), t_ns, lead_mode,
                track_frame=frame_rec, lane_frame=lane_by_frame.get(fid),
                margin_frac=margin_frac, corridor_max_m=corridor_max_m,
            )
            if holder is not None:
                pred_lead, _ = holder.update(pred_lead, records, t_ns)
            if pred_lead is not None:
                lead_both += 1
                tid = str(pred_lead.get("track_id"))
                pbb = det_bbox.get(tid)
                if pbb is not None and box_iou(pbb, gt_lead["bbox"]) >= IOU_THRESH:
                    lead_id += 1
                fused = pred_lead.get("fused") or {}
                rng = fused.get("range_longitudinal_m")
                if rng is not None and gt_lead["gt_longitudinal_m"] > 0:
                    try:
                        pred_r = float(rng)
                    except (TypeError, ValueError):
                        pred_r = None
                    if pred_r is not None and math.isfinite(pred_r):
                        lead_absrels.append(
                            abs(pred_r - gt_lead["gt_longitudinal_m"]) / gt_lead["gt_longitudinal_m"]
                        )

    return {
        "absrels": absrels,
        "gt_n": gt_n,
        "matched_n": matched_n,
        "bin_absrel": bin_absrel,
        "bin_gt": bin_gt,
        "bin_matched": bin_matched,
        "lead_gt": lead_gt,
        "lead_both": lead_both,
        "lead_id": lead_id,
        "lead_absrels": lead_absrels,
    }


def metrics_from_raw(raw: dict, seq_id: str | None = None) -> dict:
    object_overall = summarise_absrel(raw["absrels"], raw["gt_n"], raw["matched_n"])
    object_by_bin = {
        k: summarise_absrel(raw["bin_absrel"][k], raw["bin_gt"][k], raw["bin_matched"][k])
        for k in raw["bin_gt"]
    }
    lead = {
        "gt_lead_frames": raw["lead_gt"],
        "pred_and_gt_frames": raw["lead_both"],
        "coverage": round(raw["lead_both"] / raw["lead_gt"], 6) if raw["lead_gt"] else None,
        "identity_accuracy": (
            round(raw["lead_id"] / raw["lead_both"], 6) if raw["lead_both"] else None
        ),
        "identity_correct": raw["lead_id"],
        "absrel": {
            "p50": pct(raw["lead_absrels"], 50),
            "p95": pct(raw["lead_absrels"], 95),
            "mean": mean_or_none(raw["lead_absrels"]),
            "n": len(raw["lead_absrels"]),
        },
    }
    out: dict = {
        "object_range": {"overall": object_overall, "by_bin": object_by_bin},
        "lead": lead,
    }
    if seq_id is not None:
        out["sequence_id"] = seq_id
    return out


def plot_by_bin(summary: dict, out_path: Path) -> None:
    """Bar chart of coverage and AbsRel p50 per distance bin (from JSON numbers)."""
    by_bin = summary["object_range"]["by_bin"]
    labels = [f"[{int(lo)},{int(hi)})" for lo, hi in DIST_BINS]
    coverage = []
    absrel_p50 = []
    for lab in labels:
        row = by_bin.get(lab) or empty_bin_stats()
        coverage.append(0.0 if row["coverage"] is None else float(row["coverage"]))
        p50 = row.get("absrel", {}).get("p50")
        absrel_p50.append(0.0 if p50 is None else float(p50))

    x = np.arange(len(labels))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(x - width / 2, coverage, width, label="coverage", color="#4C78A8")
    ax1.set_ylabel("coverage")
    ax1.set_ylim(0.0, 1.05)
    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, absrel_p50, width, label="AbsRel p50", color="#F58518")
    ax2.set_ylabel("AbsRel p50")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("GT longitudinal bin (m)")
    ax1.set_title("KITTI range by distance bin")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def resolve_sequence_id(track_frames: list[dict]) -> str:
    for fr in track_frames:
        src = fr.get("source") or {}
        sid = src.get("sequence_id")
        if sid is not None and str(sid) != "":
            return str(sid)
    raise SystemExit("track_frames missing source.sequence_id")


def evaluate_runs(
    kitti_root: Path,
    run_dirs: list[Path],
    lead_mode: str,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
    lead_hold_s: float = 0.0,
) -> dict:
    label_dir = kitti_root / "training" / "label_02"
    if not label_dir.is_dir():
        raise SystemExit(f"KITTI labels not found: {label_dir}")

    pool: dict = {
        "absrels": [],
        "gt_n": 0,
        "matched_n": 0,
        "bin_absrel": {f"[{int(lo)},{int(hi)})": [] for lo, hi in DIST_BINS},
        "bin_gt": {f"[{int(lo)},{int(hi)})": 0 for lo, hi in DIST_BINS},
        "bin_matched": {f"[{int(lo)},{int(hi)})": 0 for lo, hi in DIST_BINS},
        "lead_gt": 0,
        "lead_both": 0,
        "lead_id": 0,
        "lead_absrels": [],
    }
    per_sequence: list[dict] = []

    for run_dir in run_dirs:
        tf_path = find_run_file(run_dir, TRACK_FRAMES)
        tr_path = find_run_file(run_dir, TRACK_RANGE)
        try:
            cf_path = find_run_file(run_dir, CORRIDOR)
            corridor_rows = read_jsonl(cf_path)
        except SystemExit:
            if lead_mode in ("corridor", "hybrid"):
                raise
            corridor_rows = []
        try:
            lf_path = find_run_file(run_dir, LANE_FRAMES)
            lane_rows = read_jsonl(lf_path)
        except SystemExit:
            if lead_mode == "hybrid_img":
                raise
            lane_rows = []

        track_frames = read_jsonl(tf_path)
        track_risk = read_jsonl(tr_path)
        seq_id = resolve_sequence_id(track_frames)
        label_path = label_dir / f"{seq_id}.txt"
        if not label_path.is_file():
            try:
                alt = label_dir / f"{int(seq_id):04d}.txt"
            except ValueError:
                alt = label_path
            if alt.is_file():
                label_path = alt
                seq_id = f"{int(seq_id):04d}"
            else:
                raise SystemExit(f"missing labels for sequence {seq_id}: {label_path}")

        labels = load_kitti_labels(label_path)
        raw = collect_sequence_metrics(
            seq_id, labels, track_frames, track_risk, corridor_rows, lead_mode,
            lane_frames=lane_rows, margin_frac=margin_frac, corridor_max_m=corridor_max_m,
            lead_hold_s=lead_hold_s,
        )
        per_sequence.append(metrics_from_raw(raw, seq_id=seq_id))

        pool["absrels"].extend(raw["absrels"])
        pool["gt_n"] += raw["gt_n"]
        pool["matched_n"] += raw["matched_n"]
        for k in pool["bin_gt"]:
            pool["bin_absrel"][k].extend(raw["bin_absrel"][k])
            pool["bin_gt"][k] += raw["bin_gt"][k]
            pool["bin_matched"][k] += raw["bin_matched"][k]
        pool["lead_gt"] += raw["lead_gt"]
        pool["lead_both"] += raw["lead_both"]
        pool["lead_id"] += raw["lead_id"]
        pool["lead_absrels"].extend(raw["lead_absrels"])

    overall = metrics_from_raw(pool)
    return {
        "note": NOTE,
        "lead_mode": lead_mode,
        "object_range": overall["object_range"],
        "lead": overall["lead"],
        "per_sequence": per_sequence,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kitti-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--lead-mode", choices=("same_lane", "corridor", "hybrid", "hybrid_img"), required=True)
    ap.add_argument("--margin-frac", type=float, default=0.0)
    ap.add_argument("--corridor-max-m", type=float, default=40.0)
    ap.add_argument("--lead-hold-s", type=float, default=0.0,
                    help="sticky lead hold seconds (0=off)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "kitti_range_eval.json"
    png_path = out / "kitti_range_by_bin.png"
    if json_path.exists() or png_path.exists():
        raise SystemExit(f"refusing to overwrite outputs under {out}")

    summary = evaluate_runs(args.kitti_root, list(args.runs), args.lead_mode, margin_frac=args.margin_frac, corridor_max_m=args.corridor_max_m, lead_hold_s=args.lead_hold_s)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    plot_by_bin(summary, png_path)
    print(
        json.dumps(
            {"out": str(out), "sequences": len(summary["per_sequence"])},
            indent=1,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
