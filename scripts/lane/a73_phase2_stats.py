"""Summarize unreviewed Vietnam and BDD reference pseudo outputs (never accuracy)."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def fraction(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p10": None, "p50": None, "p90": None}
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {"n": len(values), "p10": round(float(p10), 3),
            "p50": round(float(p50), 3), "p90": round(float(p90), 3)}


def lane_x(lanes: list[dict], width: int, height: int, side: str) -> float | None:
    candidates = []
    # The selected CULane-aspect crop ends around 0.81H, so 0.85H is outside
    # nearly every polyline and would silently yield zero temporal samples.
    row = 0.70 * height
    for lane in lanes:
        points = sorted(lane["points"], key=lambda pt: pt[1])
        if len(points) < 2 or not (points[0][1] <= row <= points[-1][1]):
            continue
        bottom_x = points[-1][0]
        if (side == "left" and bottom_x >= width / 2) or (side == "right" and bottom_x < width / 2):
            continue
        x = float(np.interp(row, [p[1] for p in points], [p[0] for p in points]))
        candidates.append((bottom_x, x))
    if not candidates:
        return None
    return (max(candidates) if side == "left" else min(candidates))[1]


def temporal_residual(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        if row.get("source") not in {"A73", "dashcam"}:
            continue
        for side in ("left", "right"):
            x = lane_x(row["clrnet"], row["image_width"], row["image_height"], side)
            if x is not None:
                grouped[(row["source"], row["session"], side)].append((int(row["video_ms"]), x))
    residuals = []
    for samples in grouped.values():
        samples.sort()
        for a, b, c in zip(samples, samples[1:], samples[2:]):
            if not (500 <= b[0] - a[0] <= 6000 and 500 <= c[0] - b[0] <= 6000):
                continue
            expected = a[1] + (c[1] - a[1]) * (b[0] - a[0]) / (c[0] - a[0])
            residuals.append(abs(b[1] - expected))
    return quantiles(residuals)


def summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["status"] == "pseudo"]
    heights = [r["ego_geometry"]["h_m_at_assumed_lane_width_3p6m"] for r in valid if r["ego_geometry"]]
    confidence = [r["marking"][s]["confidence"] for r in valid for s in ("left", "right")
                  if r["marking"][s].get("type") is not None]
    return {"frames": len(rows), "errors": len(rows) - len(valid),
            "clrnet_lanes_per_frame_mean": round(statistics.mean(len(r["clrnet"]) for r in valid), 3) if valid else None,
            "clrnet_at_least_two": sum(len(r["clrnet"]) >= 2 for r in valid),
            "clrnet_at_least_two_rate": fraction(sum(len(r["clrnet"]) >= 2 for r in valid), len(valid)),
            "ufld_at_least_two": sum(len(r["ufld"]) >= 2 for r in valid),
            "ufld_at_least_two_rate": fraction(sum(len(r["ufld"]) >= 2 for r in valid), len(valid)),
            "ego_geometry_count": len(heights), "ego_geometry_rate": fraction(len(heights), len(valid)),
            "c16_accepted_boundary_count": len(confidence), "c16_confidence_on_accepted": quantiles(confidence),
            "height_m_given_assumed_lane_width_3p6m": quantiles(heights),
            "temporal_3point_residual_px": temporal_residual(valid)}


def run(args: argparse.Namespace) -> dict:
    with args.queue.open(encoding="utf-8-sig", newline="") as stream:
        queue = {r["frame_file"]: r for r in csv.DictReader(stream)}
    vn = records(args.vn)
    bdd = records(args.bdd)
    obj = records(args.objects)
    if not (len(vn) == len(obj) == len(queue)):
        raise ValueError("VN queue/lane/object counts differ")
    groups = defaultdict(list)
    for row in vn:
        q = queue[row["frame_file"]]
        group = "day" if q["source"] == "A73" else ("night" if q["reason"] == "night" else "dusk")
        groups[group].append(row)
    valid_obj = [r for r in obj if r["status"] == "pseudo"]
    boxes = [box for row in valid_obj for box in row["boxes"]]
    output = {"schema": "a73-phase2-unreviewed-pseudo-metrics-v1", "ground_truth": False,
              "accuracy": None, "vn": summarize(vn), "lighting": {k: summarize(v) for k, v in sorted(groups.items())},
              "bdd_val_reference_40": summarize(bdd),
              "object": {"frames": len(obj), "errors": len(obj) - len(valid_obj), "boxes": len(boxes),
                         "boxes_per_frame_mean": round(len(boxes) / len(valid_obj), 3),
                         "frames_with_box": sum(bool(r["boxes"]) for r in valid_obj),
                         "class_counts": dict(Counter(b["label"] for b in boxes))},
              "limitations": ["No human-reviewed Vietnam labels, so none of these are accuracy or domain-gap error estimates.",
                              "BDD reference is only 40 selected still images, not matched by camera/lighting/road; temporal residual is N/A.",
                              "3-point temporal residual combines model instability, curves, camera motion and sampling; it is not isolated jitter.",
                              "Lane confidence unavailable from current CLRNet/UFLD decoder; C16 confidence is uncalibrated.",
                              "Height assumes flat road and 3.6 m lane width and is filtered by geometry plausibility gates."]}
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "vn", "bdd", "objects", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    result = run(parser.parse_args())
    print(json.dumps({"vn_frames": result["vn"]["frames"], "object_boxes": result["object"]["boxes"],
                      "bdd_frames": result["bdd_val_reference_40"]["frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
