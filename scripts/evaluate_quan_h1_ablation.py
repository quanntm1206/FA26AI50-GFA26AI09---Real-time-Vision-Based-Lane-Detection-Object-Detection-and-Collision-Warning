"""Freeze H1 from Town04 development and test unchanged on Town10HD.

All marking scores are CARLA metadata-agreement proxies, never human or legal
accuracy. The H1 module is research-only and leaves frozen H0/APK untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from adas_baselines.lane.legal_style_h1 import classify_lane_style_h1
from scripts.evaluate_quan_continuous_pilot import matched_pixel_lane, profile_from_camera, validate_inference_binding
from scripts.evaluate_quan_r2_style_ablation import FRAME_SCHEDULE, _classify, _map_line, select_balanced_frames


H1_SOURCE = Path(__file__).resolve().parents[1] / "src/adas_baselines/lane/legal_style_h1.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_h1(rows: list[dict]) -> dict:
    single = [r for r in rows if r["metadata"]["multiplicity"] == "single"
              and r["metadata"]["style"] in ("solid", "dashed")]
    color_rows = [r for r in rows if r["metadata"]["color"] in ("white", "yellow")]
    arms = {}
    for arm in ("h0_detector", "h1_detector", "h0_oracle", "h1_oracle"):
        styles = Counter(r[arm]["style"] for r in rows)
        colors = Counter(r[arm]["color"] for r in rows)
        arms[arm] = {"style_predictions": dict(sorted(styles.items())),
                     "color_predictions": dict(sorted(colors.items())),
                     "style_unknown": styles["unknown"], "color_unknown": colors["unknown"],
                     "style_proxy_match": sum(r[arm]["style"] == r["metadata"]["style"] for r in single),
                     "style_proxy_denominator": len(single),
                     "color_proxy_match": sum(r[arm]["color"] == r["metadata"]["color"] for r in color_rows),
                     "color_proxy_denominator": len(color_rows)}
    return {"frames": len(rows), "human_verified": False,
            "reference_label": "CARLA metadata proxy, with representative agent-only render review",
            "single_style_proxy_frames": len(single),
            "double_style_excluded_frames": sum(r["metadata"]["multiplicity"] == "double" for r in rows),
            "unknown_style_metadata_frames": len(rows) - len(single),
            **arms}


def run_ablation(capture_root: Path, output_dir: Path, *, split_role: str,
                 expected_h1_sha256: str | None = None) -> dict:
    if split_role not in ("development", "unseen_holdout"):
        raise ValueError("split_role must be development or unseen_holdout")
    h1_hash = sha(H1_SOURCE)
    if split_role == "unseen_holdout" and (expected_h1_sha256 is None or
                                            h1_hash.lower() != expected_h1_sha256.lower()):
        raise RuntimeError("H1 source changed after development freeze")
    cap_path = capture_root / "capture_report.json"
    cap = json.loads(cap_path.read_text(encoding="utf-8"))
    expected_map = "Town04_Opt" if split_role == "development" else "Town10HD_Opt"
    if not cap["map"].endswith("/" + expected_map) or cap["frame_count"] != 1800 or cap["episode_count"] != 24:
        raise RuntimeError("H1 split/map/full-coverage protocol mismatch")
    prediction_dir = capture_root / "predictions/clrnet"
    inference_path = prediction_dir / "inference_manifest.json"
    predictions = sorted(p for p in prediction_dir.glob("*.json") if p.name != inference_path.name)
    inference = validate_inference_binding(capture_root, cap, predictions)
    all_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((capture_root / "records").glob("*.json"))]
    if len(all_records) != 1800 or len(predictions) != 1800:
        raise RuntimeError("H1 source coverage mismatch")
    selected = select_balanced_frames(all_records)
    profile = profile_from_camera(cap["camera"])
    rows = []
    for raw in selected:
        sample = raw["sample_id"]
        pred = json.loads((prediction_dir / (sample + ".json")).read_text(encoding="utf-8"))
        if any(pred[key] != raw[key] for key in ("sample_id", "episode_id", "frame_index", "timestamp_ns", "image_sha256")):
            raise RuntimeError(f"H1 sample/prediction identity mismatch: {sample}")
        image_path = Path(raw["image_path"])
        if sha(image_path) != raw["image_sha256"]:
            raise RuntimeError(f"H1 image hash mismatch: {sample}")
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"H1 image decode failed: {sample}")
        side = raw["side"]
        detector_line = matched_pixel_lane(pred["pixel_lanes"], pred[f"{side}_ground_points_m"], profile)
        map_line = _map_line(raw, side, profile, 270.0)
        metadata = raw["marking_metadata"][side]
        rows.append({"sample_id": sample, "episode_id": raw["episode_id"],
                     "frame_index": raw["frame_index"], "scenario": raw["scenario"],
                     "side": side, "maneuver": raw["maneuver"],
                     "weather": raw.get("weather", "clear_noon"),
                     "image_path": str(image_path), "image_sha256": raw["image_sha256"],
                     "metadata": metadata, "human_verified": False,
                     "detector_line_available": detector_line is not None,
                     "map_line_point_count": len(map_line),
                     "h0_detector": _classify(image, detector_line),
                     "h1_detector": classify_lane_style_h1(image, detector_line).to_dict(),
                     "h0_oracle": _classify(image, map_line),
                     "h1_oracle": classify_lane_style_h1(image, map_line).to_dict(),
                     "legal_decision": "not_evaluated"})
    if len(rows) != 24 * len(FRAME_SCHEDULE):
        raise RuntimeError("H1 balanced sample count mismatch")
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        mark = row["metadata"]
        by_stratum[f"{row['scenario']}/{row['side']}/{mark['color']}/{mark['style']}/{mark['multiplicity']}"] .append(row)
    cases = []
    for key, items in sorted(by_stratum.items()):
        failures = [r for r in items if r["metadata"]["multiplicity"] == "single"
                    and (r["h1_detector"]["style"] != r["metadata"]["style"] or
                         r["h1_detector"]["color"] != r["metadata"]["color"])]
        for row in sorted(failures, key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest())[:4]:
            cases.append({"stratum": key, "sample_id": row["sample_id"],
                          "image_path": row["image_path"], "image_sha256": row["image_sha256"],
                          "selection": "sha256(sample_id) ascending among H1 detector proxy errors; post-hoc gallery only"})
    output_dir.mkdir(parents=True, exist_ok=False)
    record_path = output_dir / "paired_records.jsonl"
    with record_path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    gallery_path = output_dir / "failure_gallery.json"
    gallery_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = {"schema": "quan-h1-style-ablation-v1", "status": "simulator_proxy_diagnostic_only",
              "split_role": split_role, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "capture_report_sha256": sha(cap_path), "inference_manifest_sha256": sha(inference_path),
              "model_sha256": inference["model_sha256"], "h1_source_sha256": h1_hash,
              "sampling": {"frame_indices_per_episode": FRAME_SCHEDULE, "episode_count": 24,
                           "no_outcome_based_filter": True},
              "overall": summarize_h1(rows),
              "by_stratum": {key: summarize_h1(items) for key, items in sorted(by_stratum.items())},
              "paired_records_sha256": sha(record_path), "failure_gallery_sha256": sha(gallery_path),
              "failure_gallery_cases": len(cases),
              "limitations": ["CARLA metadata and map polyline share source; not human framewise paint truth",
                              "Town04 development thresholds cannot be retuned on Town10HD holdout",
                              "Double-line style excluded; H1 does not infer multiplicity",
                              "No road accuracy, legal decision, A73 timing or warning release"]}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-role", choices=("development", "unseen_holdout"), required=True)
    parser.add_argument("--expected-h1-sha256")
    args = parser.parse_args()
    report = run_ablation(args.capture_root, args.output_dir, split_role=args.split_role,
                          expected_h1_sha256=args.expected_h1_sha256)
    print(json.dumps({"status": report["status"], "split_role": report["split_role"],
                      "h1_source_sha256": report["h1_source_sha256"],
                      "overall": report["overall"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
