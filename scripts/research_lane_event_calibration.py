"""Read-only CARLA pilot of event-calibrated *image* crossing cues.

This is deliberately not an ego-footprint estimator or a deployable warning.
Labels are read only to calibrate seed 201 and to score seed 211; predictor
features use a frozen UFLD ONNX and RGB frames alone.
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
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adas_baselines.lane.demo_video import UfldOnnxPredictor  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slot_features(logits: np.ndarray, *, width: int, height: int, minimum_y: int) -> dict[str, dict | None]:
    """Use exactly the UFLD row-anchor decoder arithmetic, retaining slot IDs."""
    raw = np.asarray(logits)
    if raw.shape != (1, 201, 18, 4) or not np.isfinite(raw).all():
        raise ValueError("invalid UFLD logits")
    if (width, height) != (1640, 590):
        raise ValueError("pilot is locked to 1640x590 CARLA frames")
    raw = raw[0, :, ::-1, :].astype(np.float64)
    scores = raw[:-1] - raw[:-1].max(axis=0, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    positions = np.sum(probabilities * np.arange(1, 201)[:, None, None], axis=0)
    positions[np.argmax(raw, axis=0) == 200] = 0
    result: dict[str, dict | None] = {}
    for slot in range(4):
        key = str(slot)
        if np.count_nonzero(positions[:, slot]) <= 2:
            result[key] = None
            continue
        visible = np.flatnonzero(positions[:, slot] > 0)
        row = int(visible[0])
        y = float(590 - row * 20 - 1)
        if y < minimum_y:
            result[key] = None
            continue
        location = positions[row, slot]
        x_ref = location * (799.0 / 199.0) * 1640.0 / 800.0 - 1.0
        x = float(np.clip(x_ref, 0, width - 1))
        result[key] = {"x_norm": x / width, "y_px": y, "visible_rows": int(len(visible))}
    return result


def calibrate(rows: list[dict], side: str, *, seed: int = 201) -> dict:
    anchors: list[dict] = []
    baseline: list[float] = []
    for scenario in ("curve", "straight", "slope"):
        episode = sorted((r for r in rows if r["seed"] == seed and r["side"] == side
                          and r["scenario"] == scenario and r["maneuver"] == "cross"),
                         key=lambda r: r["frame_index"])
        first_positive = next((r for r in episode
                               if r["gt_m"] is not None and r["gt_m"] >= 0.05), None)
        if first_positive is not None and first_positive["feature"] is not None:
            anchors.append({"scenario": scenario, "sample_id": first_positive["sample_id"],
                            "x_norm": first_positive["feature"]})
        baseline.extend(r["feature"] for r in episode[:10] if r["feature"] is not None)
    if len(anchors) < 2 or not baseline:
        return {"status": "incomplete", "reason": "TOO_FEW_EVENT_ANCHORS",
                "anchors": anchors, "baseline_count": len(baseline)}
    threshold = statistics.median(a["x_norm"] for a in anchors)
    baseline_x = statistics.median(baseline)
    if abs(threshold - baseline_x) < 1e-6:
        return {"status": "incomplete", "reason": "NO_DIRECTION_SEPARATION",
                "anchors": anchors, "baseline_median": baseline_x}
    return {"status": "ready", "threshold_x_norm": threshold,
            "direction": "greater_equal" if threshold > baseline_x else "less_equal",
            "baseline_median_x_norm": baseline_x, "anchors": anchors,
            "baseline_count": len(baseline)}


def classify(feature: float | None, calibration: dict) -> bool | None:
    if feature is None or calibration.get("status") != "ready":
        return None
    if calibration["direction"] == "greater_equal":
        return feature >= calibration["threshold_x_norm"]
    return feature <= calibration["threshold_x_norm"]


def score(rows: list[dict], calibration: dict) -> dict:
    valid = [r for r in rows if r["gt_m"] is not None]
    tp = fp = fn = tn = unknown = stay_fp = stay_count = 0
    for row in valid:
        truth = row["gt_m"] >= 0.05
        prediction = classify(row["feature"], calibration)
        unknown += int(prediction is None)
        positive = prediction is True
        tp += int(truth and positive)
        fp += int(not truth and positive)
        fn += int(truth and not positive)
        tn += int(not truth and not positive)
        if row["maneuver"] == "stay":
            stay_count += 1
            stay_fp += int(positive)
    denominator = 2 * tp + fp + fn
    return {"valid_gt": len(valid), "known_prediction": len(valid) - unknown,
            "coverage": (len(valid) - unknown) / len(valid) if valid else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "unknown": unknown,
            "f1": 2 * tp / denominator if denominator else None,
            "stay_fp": stay_fp, "stay_frames": stay_count,
            "stay_fp_rate": stay_fp / stay_count if stay_count else None}


def infer_frame(predictor: UfldOnnxPredictor, image: np.ndarray, minimum_y: int) -> dict[str, dict | None]:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = Image.fromarray(rgb).resize((800, 288), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    tensor = np.ascontiguousarray(((array - mean) / std).transpose(2, 0, 1)[None])
    logits = predictor.session.run(["logits"], {"images": tensor})[0]
    return slot_features(logits, width=image.shape[1], height=image.shape[0], minimum_y=minimum_y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol_path, out = args.protocol.resolve(strict=True), args.out.resolve()
    if out.exists():
        raise FileExistsError(f"output exists: {out}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if protocol.get("schema") != "lane-event-calibration-protocol-v1":
        raise ValueError("protocol schema mismatch")
    source, model = Path(protocol["source_records"]), Path(protocol["model_path"])
    if sha256(source) != protocol["source_records_sha256"] or sha256(model) != protocol["model_sha256"]:
        raise ValueError("source/model hash mismatch")
    if (protocol["split"] != {"calibration_seed": 201, "assessment_seed": 211,
                              "note": "same scripted routes; assessment is within-route and optimistic, not independent map"}
            or protocol["feature"]["side_slot"] != {"left": 1, "right": 2}
            or protocol["feature"]["minimum_visible_y_px"] != 449):
        raise ValueError("locked pilot protocol changed")
    source_rows = [json.loads(line) for line in source.open(encoding="utf-8")]
    if len(source_rows) != 1800 or len({r["sample_id"] for r in source_rows}) != 1800:
        raise ValueError("expected 1800 unique frozen CARLA records")
    out.mkdir(parents=True)
    report: dict = {"schema": "lane-event-calibration-pilot-v1", "status": "incomplete",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "protocol_sha256": sha256(protocol_path),
                    "source_records_sha256": protocol["source_records_sha256"],
                    "model_sha256": protocol["model_sha256"],
                    "claim_scope": "CARLA_within_route_diagnostic_only",
                    "warnings_enabled": False}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictor = UfldOnnxPredictor(model)
    rows: list[dict] = []
    started = time.perf_counter()
    try:
        with (out / "features.jsonl").open("w", encoding="utf-8") as stream:
            for record in source_rows:
                image_path = Path(record["image_path"])
                if sha256(image_path) != record["image_sha256"]:
                    raise ValueError(f"image hash mismatch: {record['sample_id']}")
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"image decode failure: {record['sample_id']}")
                slots = infer_frame(predictor, image, minimum_y=449)
                side = record["side"]
                target = slots[str(protocol["feature"]["side_slot"][side])]
                row = {"sample_id": record["sample_id"], "episode_id": record["episode_id"],
                       "frame_index": record["frame_index"], "timestamp_ns": record["timestamp_ns"],
                       "image_sha256": record["image_sha256"], "scenario": record["scenario"],
                       "side": side, "maneuver": record["maneuver"], "seed": record["seed"],
                       "gt_m": record["ground_truth_signed_intrusion_m"],
                       "feature": None if target is None else target["x_norm"], "slots": slots}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
        calibrations = {side: calibrate(rows, side) for side in ("left", "right")}
        assessment = [r for r in rows if r["seed"] == 211]
        overall = score(assessment, {"status": "incomplete"}) if any(
            c["status"] != "ready" for c in calibrations.values()) else None
        by_group = {}
        if overall is None:
            scored_rows = [{**r, "prediction": classify(r["feature"], calibrations[r["side"]])}
                           for r in assessment]
            with (out / "assessment_predictions.jsonl").open("w", encoding="utf-8") as stream:
                for row in scored_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            by_group = {f"{scenario}_{side}": score(
                [r for r in assessment if r["scenario"] == scenario and r["side"] == side],
                calibrations[side]) for scenario in ("curve", "straight", "slope")
                for side in ("left", "right")}
            overall = {side: score([r for r in assessment if r["side"] == side],
                                   calibrations[side]) for side in ("left", "right")}
        gate = all(c["status"] == "ready" for c in calibrations.values()) and all(
            item["coverage"] >= 0.90 and item["f1"] >= 0.90 and item["stay_fp_rate"] <= 0.05
            for item in by_group.values())
        report.update(status="complete", calibration=calibrations,
                      assessment=overall, by_scenario_side=by_group,
                      decision="GO_TO_UNSEEN_CONFIRMATION_ONLY" if gate else "NO_GO_IMAGE_EVENT_THRESHOLD",
                      gate_pass=gate, elapsed_s=time.perf_counter() - started,
                      feature_records_sha256=sha256(out / "features.jsonl"))
        if (out / "assessment_predictions.jsonl").exists():
            report["assessment_predictions_sha256"] = sha256(out / "assessment_predictions.jsonl")
    except Exception as exc:
        report.update(error=type(exc).__name__ + ": " + str(exc),
                      processed_records=len(rows), elapsed_s=time.perf_counter() - started)
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(json.dumps({"out": str(out / "summary.json"), "decision": report["decision"],
                      "gate_pass": gate, "elapsed_s": report["elapsed_s"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
