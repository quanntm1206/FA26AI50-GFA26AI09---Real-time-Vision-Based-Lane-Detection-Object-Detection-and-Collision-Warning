"""Evaluate unseen CARLA map/weather with frozen pilot warning thresholds.

No threshold search, model training, legal decision, or oracle pose in predictor.
Episodes containing any GT null are excluded in full from early-event metrics.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

from scripts.evaluate_quan_continuous_pilot import (
    HORIZON_S, LOOKAHEAD_X_M, early_metrics, interpolate, label_future_crossing,
    validate_inference_binding,
)


SCORES = ("one_frame", "causal_trend")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_equal(actual: str, expected: str) -> bool:
    return len(actual) == len(expected) == 64 and actual.lower() == expected.lower()


def frozen_thresholds(pilot_summary: dict) -> dict[str, float]:
    values = {key: pilot_summary["early_warning"][key]["threshold_selected_on_seed_201"]["threshold"]
              for key in SCORES}
    if any(value is None or not math.isfinite(float(value)) for value in values.values()):
        raise ValueError("pilot development threshold missing/non-finite")
    return {key: float(value) for key, value in values.items()}


def _alert_events(rows: list[dict], score_name: str, threshold: float) -> dict:
    """Count alert rising edges rather than treating every positive frame as a new alert."""
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["early_eval"]:
            by_episode[row["episode_id"]].append(row)
    false_onsets = true_onsets = 0
    true_leads = []
    any_false_episode = 0
    for episode in by_episode.values():
        previous = False
        episode_false = False
        for row in sorted(episode, key=lambda r: r["frame_index"]):
            score = row["early_scores"][score_name]
            active = score is not None and score >= threshold
            if active and not previous:
                if row["early_label"]:
                    true_onsets += 1
                    if row["event_timestamp_ns"] is not None:
                        true_leads.append((row["event_timestamp_ns"] - row["timestamp_ns"]) / 1e9)
                else:
                    false_onsets += 1
                    episode_false = True
            previous = active
        any_false_episode += episode_false
    eligible_seconds = sum(len(episode) * 0.1 for episode in by_episode.values())
    return {"eligible_episodes": len(by_episode), "eligible_seconds": eligible_seconds,
            "false_alert_onsets": false_onsets, "true_alert_onsets": true_onsets,
            "episodes_with_false_alert": any_false_episode,
            "false_alert_onsets_per_eligible_hour": false_onsets * 3600 / eligible_seconds if eligible_seconds else None,
            "true_alert_lead_median_s": statistics.median(true_leads) if true_leads else None,
            "rate_warning": "short scripted clips; not an operational false-alert/hour estimate"}


def evaluate_early_rows(rows: list[dict], thresholds: dict[str, float]) -> dict:
    if any(key not in thresholds or not math.isfinite(thresholds[key]) for key in SCORES):
        raise ValueError("frozen thresholds required")
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_episode[row["episode_id"]].append(row)
    invalid_ids = []
    for episode_id, episode in sorted(by_episode.items()):
        episode.sort(key=lambda r: r["frame_index"])
        if any(row["ground_truth_signed_intrusion_m"] is None for row in episode):
            invalid_ids.append(episode_id)
        label_future_crossing(episode)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["overall"].append(row)
        for field in ("scenario", "weather", "side", "maneuver"):
            if field in row:
                groups[field + ":" + str(row[field])].append(row)
        if "scenario" in row and "weather" in row:
            groups["scenario_weather:" + row["scenario"] + "/" + row["weather"]].append(row)
    scored = {}
    common = {}
    events = {}
    for group_name, members in sorted(groups.items()):
        scored[group_name] = {key: early_metrics(members, key, thresholds[key]) for key in SCORES}
        common_rows = [r for r in members if r["early_eval"] and
                       all(r["early_scores"][key] is not None for key in SCORES)]
        common[group_name] = {"frames": len(common_rows),
                              "metrics": {key: early_metrics(common_rows, key, thresholds[key])
                                          for key in SCORES}}
        events[group_name] = {key: _alert_events(members, key, thresholds[key]) for key in SCORES}
    return {"gt_invalid_episode_count": len(invalid_ids),
            "gt_invalid_episode_ids": invalid_ids,
            "eligible_episode_count": len(by_episode) - len(invalid_ids),
            "episode_count": len(by_episode),
            "eligible_frame_count": sum(r["early_eval"] for r in rows),
            "eligible_positive_frames": sum(r["early_eval"] and r["early_label"] for r in rows),
            "thresholds_from_pilot_seed_201": thresholds,
            "overall": scored["overall"], "by_stratum": scored,
            "common_score_frames": common,
            "alert_event_diagnostics": events}


def _scores_for_episode(raws_and_predictions: list[tuple[dict, dict]]) -> list[dict]:
    trends: list[tuple[float, float]] = []
    output = []
    for raw, pred in raws_and_predictions:
        side = raw["side"]
        selected = [[float(p[0]), float(p[1])] for p in pred[f"{side}_ground_points_m"]]
        stamp = raw["timestamp_ns"]
        lookahead_y = interpolate(selected, LOOKAHEAD_X_M)
        footprint = raw["ego_footprint_vehicle_m"]
        ego_edge = max(p[1] for p in footprint) if side == "left" else min(p[1] for p in footprint)
        score = ((ego_edge - lookahead_y) if side == "left" else (lookahead_y - ego_edge)) if lookahead_y is not None else None
        if score is None:
            trends.clear()
        else:
            trends.append((stamp / 1e9, score))
            trends = trends[-5:]
        if len(trends) >= 3 and trends[-1][0] > trends[0][0]:
            mean_t = statistics.mean(p[0] for p in trends)
            mean_y = statistics.mean(p[1] for p in trends)
            denominator = sum((t - mean_t)**2 for t, _ in trends)
            derivative = sum((t - mean_t) * (y - mean_y) for t, y in trends) / denominator if denominator else 0.0
            trend_score = score + HORIZON_S * derivative
        else:
            trend_score = None
        output.append({"sample_id": raw["sample_id"], "episode_id": raw["episode_id"],
                       "frame_index": raw["frame_index"], "timestamp_ns": stamp,
                       "scenario": raw["scenario"], "weather": raw["weather"],
                       "side": side, "maneuver": raw["maneuver"],
                       "image_path": raw["image_path"], "image_sha256": raw["image_sha256"],
                       "ground_truth_signed_intrusion_m": raw["ground_truth_signed_intrusion_m"][side],
                       "early_scores": {"one_frame": score, "causal_trend": trend_score},
                       "reason_codes": [] if selected else ["SELECTED_BOUNDARY_UNAVAILABLE"]})
    return output


def evaluate_holdout(capture_root: Path, pilot_summary_path: Path, output_dir: Path,
                     *, expected_pilot_sha256: str) -> dict:
    if not hash_equal(sha(pilot_summary_path), expected_pilot_sha256):
        raise RuntimeError("frozen pilot summary hash mismatch")
    pilot = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
    thresholds = frozen_thresholds(pilot)
    capture_path = capture_root / "capture_report.json"
    cap = json.loads(capture_path.read_text(encoding="utf-8"))
    if cap.get("schema") != "carla-r3-town10hd-holdout-v1" or cap.get("status") != "CAPTURE_COMPLETE":
        raise RuntimeError("R3 capture incomplete or wrong schema")
    if cap["map"] == "Carla/Maps/Town04_Opt" or cap["frame_count"] != 1800 or cap["episode_count"] != 24:
        raise RuntimeError("R3 unseen-map/full-coverage protocol mismatch")
    inference_path = capture_root / "predictions/clrnet/inference_manifest.json"
    prediction_files = sorted(p for p in inference_path.parent.glob("*.json") if p.name != inference_path.name)
    inference = validate_inference_binding(capture_root, cap, prediction_files)
    if inference["model_sha256"] != pilot["frozen_model_sha256"]:
        raise RuntimeError("frozen CLRNet model mismatch")
    if sha(capture_root / "route_inventory.json") != cap["route_inventory_sha256"]:
        raise RuntimeError("R3 route inventory hash mismatch")
    raw_files = sorted((capture_root / "records").glob("*.json"))
    if len(raw_files) != cap["frame_count"] or len(prediction_files) != cap["frame_count"]:
        raise RuntimeError("R3 raw/prediction count mismatch")
    pred_paths = {p.stem: p for p in prediction_files}
    by_episode: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for raw_path in raw_files:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        prediction_path = pred_paths.get(raw["sample_id"])
        if prediction_path is None:
            raise RuntimeError(f"R3 prediction missing: {raw['sample_id']}")
        pred = json.loads(prediction_path.read_text(encoding="utf-8"))
        if any(raw[key] != pred[key] for key in ("sample_id", "episode_id", "frame_index", "timestamp_ns", "image_sha256")):
            raise RuntimeError(f"R3 prediction identity mismatch: {raw['sample_id']}")
        by_episode[raw["episode_id"]].append((raw, pred))
    rows = []
    for episode_id, episode in sorted(by_episode.items()):
        episode.sort(key=lambda pair: pair[0]["frame_index"])
        if len(episode) != 75 or [r["frame_index"] for r, _ in episode] != list(range(75)):
            raise RuntimeError(f"R3 episode frame gap: {episode_id}")
        if any(a["timestamp_ns"] >= b["timestamp_ns"] for (a, _), (b, _) in zip(episode, episode[1:])):
            raise RuntimeError(f"R3 non-monotonic timestamp: {episode_id}")
        rows.extend(_scores_for_episode(episode))
    result = evaluate_early_rows(rows, thresholds)
    output_dir.mkdir(parents=True, exist_ok=False)
    record_path = output_dir / "records.jsonl"
    with record_path.open("x", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["sample_id"]):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {"schema": "quan-r3-unseen-map-early-warning-v1", "status": "simulator_holdout_only",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "claim_scope": "Town10HD_Opt scripted control; not road safety or A73 release",
              "capture_report_sha256": sha(capture_path),
              "inference_manifest_sha256": sha(inference_path),
              "pilot_summary_sha256": sha(pilot_summary_path),
              "model_sha256": inference["model_sha256"],
              "record_count": len(rows), "records_sha256": sha(record_path),
              **result,
              "limitations": ["One map with two weather settings; not naturalistic driving",
                              "Episodes with any GT null excluded entirely; curve claims require denominators",
                              "False alerts/hour uses only short eligible pre-event windows",
                              "No threshold chosen from Town10HD holdout", "No legal or road accuracy"]}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--pilot-summary-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_holdout(args.capture_root, args.pilot_summary, args.output_dir,
                              expected_pilot_sha256=args.pilot_summary_sha256)
    print(json.dumps({"status": report["status"], "record_count": report["record_count"],
                      "eligible_episodes": report["eligible_episode_count"],
                      "excluded_episodes": report["gt_invalid_episode_count"],
                      "overall": report["overall"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
