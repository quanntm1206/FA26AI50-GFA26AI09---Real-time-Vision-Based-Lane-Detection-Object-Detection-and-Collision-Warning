"""Paired H0 appearance ablation on frozen detector line vs CARLA map-line proxy.

The map-projected line is not a human-reviewed painted-line annotation. This
script does not tune H0, re-infer lanes, or make legal decisions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from adas_baselines.lane.legal_style import classify_lane_style
from scripts.audit_quan_continuous_pilot import load_frozen_records
from scripts.evaluate_quan_carla_metric import project_world_to_pixel
from scripts.evaluate_quan_continuous_pilot import (
    matched_pixel_lane, profile_from_camera, validate_inference_binding,
)


FRAME_SCHEDULE = tuple(range(0, 75, 8))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_balanced_frames(rows: list[dict]) -> list[dict]:
    """Same ten predeclared frame indices for every episode; no outcome filter."""
    selected = [r for r in rows if r["frame_index"] in FRAME_SCHEDULE]
    by_episode: dict[str, list[int]] = defaultdict(list)
    for row in selected:
        by_episode[row["episode_id"]].append(row["frame_index"])
    if any(sorted(frames) != list(FRAME_SCHEDULE) for frames in by_episode.values()):
        raise RuntimeError("balanced frame schedule is incomplete")
    return sorted(selected, key=lambda r: (r["episode_id"], r["frame_index"]))


def summarize_pairs(pairs: list[dict]) -> dict:
    arms = {}
    for arm in ("detector", "oracle"):
        styles = Counter(row[arm]["style"] for row in pairs)
        colors = Counter(row[arm]["color"] for row in pairs)
        arms[arm] = {
            "style_predictions": dict(sorted(styles.items())), "color_predictions": dict(sorted(colors.items())),
            "style_unknown": styles["unknown"], "color_unknown": colors["unknown"],
            "style_proxy_match": sum(r[arm]["style"] == r["metadata_style"] for r in pairs),
            "color_proxy_match": sum(r[arm]["color"] == r["metadata_color"] for r in pairs),
            "style_proxy_confusion": dict(sorted(Counter(
                f"{r['metadata_style']}->{r[arm]['style']}" for r in pairs).items())),
            "color_proxy_confusion": dict(sorted(Counter(
                f"{r['metadata_color']}->{r[arm]['color']}" for r in pairs).items())),
        }
    return {"frames": len(pairs), "human_verified": False, "reference_label": "CARLA route metadata proxy",
            "detector": arms["detector"], "oracle": arms["oracle"]}


def _map_line(raw: dict, side: str, profile, crop_top_px: float) -> list[list[float]]:
    points = []
    for world in raw["boundary_world_points_m"][side]:
        pixel = project_world_to_pixel(world, raw["camera_inverse_matrix"],
                                       profile.fx, profile.fy, profile.cx, profile.cy)
        if pixel is not None and all(math.isfinite(v) for v in pixel):
            u, v = pixel
            if 0 <= u < profile.image_width and crop_top_px <= v < profile.image_height:
                points.append([u, v])
    return points


def _classify(image: np.ndarray, points: list) -> dict:
    if points is None or len(points) < 2:
        return {"style": "unknown", "color": "unknown", "reason": "polyline_unavailable",
                "features": None, "confidence": None, "color_confidence": None}
    try:
        value = classify_lane_style(image, points)
    except ValueError as error:
        return {"style": "unknown", "color": "unknown", "reason": str(error),
                "features": None, "confidence": None, "color_confidence": None}
    return {"style": value.style, "color": value.color, "reason": value.abstention_reason,
            "features": value.features.to_dict(), "confidence": value.confidence,
            "color_confidence": value.color_confidence}


def _overlay(image: np.ndarray, detector: list | None, oracle: list,
             sample_id: str, metadata: dict, predictions: tuple[dict, dict]) -> np.ndarray:
    output = image.copy()
    for points, color in ((oracle, (220, 40, 220)), (detector or [], (0, 220, 0))):
        if len(points) >= 2:
            poly = np.asarray(points, dtype=np.float32).round().astype(np.int32)
            cv2.polylines(output, [poly], False, color, 2, cv2.LINE_AA)
    cv2.rectangle(output, (0, 0), (output.shape[1], 54), (0, 0, 0), -1)
    label = (f"{sample_id} | map-proxy {metadata['color']}/{metadata['style']} | "
             f"det {predictions[0]['color']}/{predictions[0]['style']} | "
             f"oracle {predictions[1]['color']}/{predictions[1]['style']}")
    cv2.putText(output, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def run_ablation(r0_manifest: Path, capture_root: Path, output_dir: Path,
                 *, crop_top_px: float = 270.0) -> dict:
    if crop_top_px < 0:
        raise ValueError("crop_top_px must be non-negative")
    r0 = json.loads(r0_manifest.read_text(encoding="utf-8"))
    if r0.get("schema") != "quan-continuous-r0-audit-v1":
        raise RuntimeError("R0 source manifest schema mismatch")
    source = r0["sources"]
    summary_path = Path(source["summary_path"])
    records_path = Path(source["records_path"])
    capture_path = capture_root / "capture_report.json"
    inference_path = capture_root / "predictions/clrnet/inference_manifest.json"
    for path, expected in ((summary_path, source["summary_sha256"]),
                           (records_path, source["records_sha256"]),
                           (capture_path, source["capture_report_sha256"]),
                           (inference_path, source["inference_manifest_sha256"])):
        if sha(path) != expected:
            raise RuntimeError(f"frozen source hash mismatch: {path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = select_balanced_frames(load_frozen_records(records_path, summary))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    predictions = sorted(p for p in inference_path.parent.glob("*.json") if p.name != inference_path.name)
    manifest = validate_inference_binding(capture_root, capture, predictions)
    if manifest["model_sha256"] != source["model_sha256"]:
        raise RuntimeError("frozen model hash mismatch")
    profile = profile_from_camera(capture["camera"])
    paired = []
    overlays = []
    overlay_bytes: dict[str, bytes] = {}
    frozen_h0_mismatch = 0
    for source_row in rows:
        sample = source_row["sample_id"]
        raw = json.loads((capture_root / "records" / (sample + ".json")).read_text(encoding="utf-8"))
        pred = json.loads((capture_root / "predictions/clrnet" / (sample + ".json")).read_text(encoding="utf-8"))
        if any(raw[key] != source_row[key] or pred[key] != source_row[key]
               for key in ("sample_id", "episode_id", "frame_index", "timestamp_ns", "image_sha256")):
            raise RuntimeError(f"sample identity mismatch: {sample}")
        image_path = Path(source_row["image_path"])
        if sha(image_path) != source_row["image_sha256"]:
            raise RuntimeError(f"sample image hash mismatch: {sample}")
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"image decode failed: {sample}")
        side = source_row["side"]
        detector_points = matched_pixel_lane(pred["pixel_lanes"], pred[f"{side}_ground_points_m"], profile)
        oracle_points = _map_line(raw, side, profile, crop_top_px)
        detector_result = _classify(image, detector_points)
        oracle_result = _classify(image, oracle_points)
        frozen = source_row["style_prediction"]
        frozen_h0_mismatch += int(detector_result["style"] != frozen["style"] or
                                  detector_result["color"] != frozen["color"])
        mark = source_row["marking_metadata"]
        paired.append({"sample_id": sample, "episode_id": source_row["episode_id"],
                       "frame_index": source_row["frame_index"], "scenario": source_row["scenario"],
                       "side": side, "maneuver": source_row["maneuver"], "seed": source_row["seed"],
                       "image_path": str(image_path), "image_sha256": source_row["image_sha256"],
                       "metadata_style": mark["style"], "metadata_color": mark["color"],
                       "metadata_multiplicity": mark["multiplicity"],
                       "detector_line_available": detector_points is not None,
                       "oracle_line_point_count": len(oracle_points),
                       "detector": detector_result, "oracle": oracle_result,
                       "human_verified": False, "legal_decision": "not_evaluated"})
        if source_row["seed"] == 201 and source_row["maneuver"] == "stay" and source_row["frame_index"] == 24:
            name = sample + ".png"
            overlay = _overlay(image, detector_points, oracle_points, sample, mark,
                               (detector_result, oracle_result))
            ok, encoded = cv2.imencode(".png", overlay)
            if not ok:
                raise RuntimeError(f"overlay encode failed: {sample}")
            overlay_bytes[name] = encoded.tobytes()
            overlays.append({"sample_id": sample, "overlay_path": "overlays/" + name,
                             "source_image_sha256": source_row["image_sha256"]})
    if len(paired) != 24 * len(FRAME_SCHEDULE):
        raise RuntimeError("balanced pilot sample coverage mismatch")
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for pair in paired:
        by_stratum[f"{pair['scenario']}/{pair['side']}/{pair['metadata_color']}/{pair['metadata_style']}"].append(pair)
    output_dir.mkdir(parents=True, exist_ok=False)
    data_path = output_dir / "paired_predictions.jsonl"
    with data_path.open("x", encoding="utf-8") as handle:
        for pair in paired:
            handle.write(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n")
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir()
    for name, payload in overlay_bytes.items():
        (overlay_dir / name).write_bytes(payload)
    for item in overlays:
        item["overlay_sha256"] = sha(output_dir / item["overlay_path"])
    index_path = output_dir / "overlay_index.json"
    index_path.write_text(json.dumps(overlays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"schema": "quan-r2-style-paired-ablation-v1", "status": "simulator_proxy_diagnostic_only",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "r0_manifest_path": str(r0_manifest), "r0_manifest_sha256": sha(r0_manifest),
              "model_sha256": manifest["model_sha256"], "style_source_sha256": sha(Path(__file__).resolve().parents[1] / "src/adas_baselines/lane/legal_style.py"),
              "sampling": {"frame_indices_per_episode": FRAME_SCHEDULE, "episode_count": 24,
                           "no_outcome_based_filter": True, "crop_top_px": crop_top_px},
              "overall": summarize_pairs(paired),
              "by_stratum": {k: summarize_pairs(v) for k, v in sorted(by_stratum.items())},
              "frozen_h0_reproduction_mismatch": frozen_h0_mismatch,
              "paired_predictions_sha256": sha(data_path), "overlay_index_sha256": sha(index_path),
              "overlay_count": len(overlays),
              "limitations": ["CARLA route metadata is proxy, not human framewise paint label",
                              "Map-projected line comes from same OpenDRIVE source as metadata",
                              "Style/color are confounded with scenario/side in pilot routes",
                              "No double-line or legal decision evaluated", "H0-T not rerun on sparse sampled sequence"]}
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-manifest", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-top-px", type=float, default=270.0)
    args = parser.parse_args()
    report = run_ablation(args.r0_manifest, args.capture_root, args.output_dir,
                          crop_top_px=args.crop_top_px)
    print(json.dumps({"status": report["status"], "overall": report["overall"],
                      "frozen_h0_reproduction_mismatch": report["frozen_h0_reproduction_mismatch"],
                      "overlay_count": report["overlay_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
