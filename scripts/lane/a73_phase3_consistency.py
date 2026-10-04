"""Compare two uncalibrated distance estimates and screen sparse-frame TTC candidates.

Neither output is ground truth, metric accuracy, nor a safety-grade TTC estimate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

FX_1920 = 1278.0  # Nominal assumption, not camera calibration.
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
BINS = ((5, 10), (10, 20), (20, 40), (40, 80))


def ground_plane_distance(box: list[float], geometry: dict | None, width: int) -> float | None:
    if not geometry or width <= 0:
        return None
    h = geometry.get("h_m_at_assumed_lane_width_3p6m")
    horizon = geometry.get("y_vp_px")
    if h is None or horizon is None or not 0.8 <= float(h) <= 2.5:
        return None
    denominator = float(box[3]) - float(horizon)
    if denominator <= 10:
        return None
    return (FX_1920 * width / 1920) * float(h) / denominator


def is_straight_lane(lane: dict, width: int) -> bool:
    points = lane.get("points", [])
    if len(points) < 3:
        return False
    pts = sorted(points, key=lambda point: point[1])
    x0, y0 = pts[0]
    x1, y1 = pts[-1]
    if y1 - y0 < 100:
        return False
    residual = max(abs(x - (x0 + (x1 - x0) * (y - y0) / (y1 - y0))) for x, y in pts)
    return residual <= max(20.0, width * 0.02)


def _ego_lanes(lanes: list[dict], width: int) -> dict[str, dict]:
    left, right = [], []
    for lane in lanes:
        if len(lane.get("points", [])) < 3:
            continue
        x, _ = max(lane["points"], key=lambda point: point[1])
        (left if x < width / 2 else right).append((x, lane))
    if not left or not right:
        return {}
    return {"left": max(left, key=lambda item: item[0])[1],
            "right": min(right, key=lambda item: item[0])[1]}


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union else 0.0


def guarded_ttc(track: list[dict]) -> dict | None:
    """Three observations; both ranges must close smoothly and agree with ego speed."""
    if len(track) != 3:
        return None
    gaps = [(b["t_ms"] - a["t_ms"]) / 1000 for a, b in zip(track, track[1:])]
    if any(not 0.5 <= gap <= 2.5 for gap in gaps):
        return None
    speeds = [row.get("speed_kmh") for row in track]
    if any(speed is None or not math.isfinite(float(speed)) or float(speed) < 5 for speed in speeds):
        return None
    ego_ms = float(np.median(speeds)) / 3.6
    out = {}
    for source in ("gp", "da"):
        distances = [row.get(f"{source}_m") for row in track]
        if any(z is None or not math.isfinite(float(z)) or float(z) <= 0 for z in distances):
            return None
        rates = [(float(a) - float(b)) / gap for a, b, gap in zip(distances, distances[1:], gaps)]
        if any(rate <= 0 or not 0.25 * ego_ms <= rate <= 2.5 * ego_ms for rate in rates):
            return None
        if max(rates) > 2 * min(rates):
            return None
        rate = (float(distances[0]) - float(distances[-1])) / sum(gaps)
        out[f"{source}_s"] = float(distances[-1]) / rate
    if max(out.values()) >= 3 or max(out.values()) > 1.5 * min(out.values()):
        return None
    return out


def _load_jsonl(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        return {row["frame_file"]: row for line in stream if (row := json.loads(line))}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _render_preview(event: dict, images_root: Path, output: Path) -> bool:
    frames = []
    for observation in event["observations"]:
        image_path = images_root / observation["frame_file"]
        if not image_path.is_file():
            return False
        image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return False
        x1, y1, x2, y2 = map(int, observation["xyxy"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 4)
        caption = (f"pseudo {event['label']} t={observation['t_ms']/1000:.1f}s "
                   f"GP={observation['gp_m']:.1f}m DA2={observation['da_m']:.1f}m")
        cv2.putText(image, caption, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(image, "SAMPLED FRAMES - NOT REAL-TIME VIDEO / NOT VERIFIED TTC",
                    (30, image.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        frames.append(cv2.resize(image, (960, 540)))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 1, (960, 540))
    if not writer.isOpened():
        return False
    for image in frames:
        writer.write(image)
    writer.release()
    return output.is_file() and output.stat().st_size > 0


def run(artifacts: Path, out: Path, max_events: int = 30) -> dict:
    rows = [row for row in _read_csv(artifacts / "eval_split.csv") if row["source"] == "A73"]
    lanes = _load_jsonl(artifacts / "pseudo_v1/pseudo_frames.jsonl")
    objects = _load_jsonl(artifacts / "objects_v1/object_frames.jsonl")
    depths = _load_jsonl(artifacts / "depth_v1/depth_frames.jsonl")
    counts = Counter()
    samples = []
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = row["frame_file"]
        counts["A73_frames"] += 1
        lane = lanes[key]
        geometry = lane.get("ego_geometry")
        width, height = lane["image_width"], lane["image_height"]
        ego = _ego_lanes(lane["clrnet"], width)
        if (not geometry or not ego or
                not all(is_straight_lane(value, width) for value in ego.values()) or
                not 0.2 * height < geometry.get("y_vp_px", -1) < 0.75 * height):
            counts["geometry_or_straight_gate_reject"] += 1
            continue
        counts["geometry_or_straight_gate_pass"] += 1
        boxes = objects[key]["boxes"]
        object_depth = depths[key]["object_depth"]
        if len(boxes) != len(object_depth):
            counts["unaligned_depth_frame"] += 1
            continue
        observed = []
        for box, depth in zip(boxes, object_depth):
            if box["label"] not in VEHICLES or box["xyxy"] != depth["xyxy"]:
                counts["ineligible_or_unaligned_box"] += 1
                continue
            gp = ground_plane_distance(box["xyxy"], geometry, width)
            da = depth.get("depth_median_m")
            if gp is None or da is None or not 5 <= gp <= 80 or not 5 <= float(da) <= 80:
                counts["distance_gate_reject"] += 1
                continue
            sample = {"frame_file": key, "session": row["session"], "t_ms": int(row["video_ms"]),
                      "split": row["split"], "label": box["label"], "xyxy": box["xyxy"],
                      "gp_m": gp, "da_m": float(da),
                      "speed_kmh": float(row["speed_kmh"]) if row["speed_kmh"] else None}
            samples.append(sample)
            observed.append(sample)
        by_session[row["session"]].append({"t_ms": int(row["video_ms"]), "boxes": observed})
    bins = []
    for lower, upper in BINS:
        group = [abs(row["gp_m"] - row["da_m"]) / row["da_m"] for row in samples
                 if lower <= row["da_m"] < upper]
        bins.append({"da2_bin_m": [lower, upper], "n": len(group),
                     "median_abs_relative_difference": float(np.median(group)) if group else None,
                     "p90_abs_relative_difference": float(np.percentile(group, 90)) if group else None})
    candidates = []
    for session, frames in by_session.items():
        active = []
        for frame in sorted(frames, key=lambda item: item["t_ms"]):
            pairs = []
            for track_index, track in enumerate(active):
                if frame["t_ms"] - track[-1]["t_ms"] > 2500:
                    continue
                for box_index, box in enumerate(frame["boxes"]):
                    if track[-1]["label"] == box["label"]:
                        iou = _iou(track[-1]["xyxy"], box["xyxy"])
                        if iou >= 0.35:
                            pairs.append((iou, track_index, box_index))
            used_tracks, used_boxes = set(), set()
            for _, track_index, box_index in sorted(pairs, reverse=True):
                if track_index in used_tracks or box_index in used_boxes:
                    continue
                active[track_index].append(frame["boxes"][box_index])
                used_tracks.add(track_index)
                used_boxes.add(box_index)
                if len(active[track_index]) >= 3:
                    tail = active[track_index][-3:]
                    ttc = guarded_ttc(tail)
                    if ttc:
                        candidates.append({"session": session, "label": tail[-1]["label"],
                                           "last_frame": tail[-1]["frame_file"],
                                           "ttc_experimental_s": ttc, "observations": tail})
            active = [track for track in active if frame["t_ms"] - track[-1]["t_ms"] <= 2500]
            active.extend([[box] for index, box in enumerate(frame["boxes"]) if index not in used_boxes])
    unique = {item["last_frame"]: item for item in sorted(candidates,
              key=lambda item: max(item["ttc_experimental_s"].values()))}
    events = list(unique.values())[:max_events]
    for index, event in enumerate(events, 1):
        path = out.parent / "ttc_previews" / f"event_{index:02d}.mp4"
        event["preview_file"] = str(path) if _render_preview(event, artifacts, path) else None
    result = {"status": "experimental_unvalidated", "assumptions": {
        "fx_1920_px": FX_1920, "fx_calibrated": False, "lane_width_assumed_m": 3.6,
        "road_plane_flat": True, "depth_ground_truth": False,
        "ttc_not_for_safety_decisions": True},
        "counts": dict(counts), "distance_pair_count": len(samples), "consistency_by_da2_bin": bins,
        "ttc_screened_candidates": len(candidates), "ttc_events": events}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.artifacts, args.out)
    print(json.dumps({"distance_pairs": result["distance_pair_count"],
                      "ttc_events": len(result["ttc_events"]), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
