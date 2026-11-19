"""Town04 route-held-out CARLA geometry diagnostic with RGB-only UFLD features.

Labels enter the offline fit/evaluator only. Inference receives an onboard RGB
frame, frozen ONNX model, side and a fitted profile; no pose, map or third view.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.research_lane_event_calibration import infer_frame
from scripts.research_third_view_upper_bound import vector
from src.adas_baselines.lane.demo_video import UfldOnnxPredictor


ROUTES = ("curve", "slope", "straight")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(rows: list[dict]) -> dict:
    eligible = [r for r in rows if r["truth_state"] != "unknown"]
    known = [r for r in eligible if r["prediction"] != "unknown"]
    tp = sum(r["truth_state"] == "crossed" and r["prediction"] == "crossed" for r in known)
    fp = sum(r["truth_state"] == "not_crossed" and r["prediction"] == "crossed" for r in known)
    fn = sum(r["truth_state"] == "crossed" and r["prediction"] == "not_crossed" for r in known)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    stay = [r for r in known if r["maneuver"] == "stay"]
    return {"frames": len(rows), "eligible": len(eligible), "known_prediction": len(known),
            "coverage": len(known) / len(eligible) if eligible else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1_on_known": f1,
            "stay_fp": sum(r["prediction"] == "crossed" for r in stay),
            "stay_known": len(stay),
            "stay_fp_rate": (sum(r["prediction"] == "crossed" for r in stay) / len(stay)
                             if stay else None)}


def camera_features(records: list[dict], model: Path) -> list[dict]:
    predictor = UfldOnnxPredictor(model)
    features = []
    for record in records:
        image_meta = record["images"]["onboard"]
        image_path = Path(image_meta["path"])
        if sha256(image_path) != image_meta["sha256"]:
            raise ValueError("onboard image hash mismatch")
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != (590, 1640):
            raise ValueError("onboard image decode/shape mismatch")
        slots = infer_frame(predictor, image, minimum_y=449)
        features.append({"sample_id": record["sample_id"], "episode_id": record["episode_id"],
                         "scenario": record["route"], "side": record["side"],
                         "maneuver": record["maneuver"], "frame_index": record["frame_index"],
                         "timestamp_ns": image_meta["timestamp_ns"],
                         "image_sha256": image_meta["sha256"], "slots": slots})
    return features


def evaluate(features: list[dict], truth: dict, *, deadband_m: float = 0.05) -> tuple[list[dict], dict]:
    if deadband_m != 0.05 or truth.get("schema") != "quan-carla-geometry-truth-sidecar-v1":
        raise ValueError("locked CARLA geometry protocol mismatch")
    if len(features) != len(truth["rows"]) or len({r["sample_id"] for r in features}) != len(features):
        raise ValueError("feature/truth coverage mismatch")
    labels = {r["sample_id"]: r for r in truth["rows"]}
    if set(labels) != {r["sample_id"] for r in features}:
        raise ValueError("feature/truth sample mismatch")
    joined = []
    for feature in features:
        label = labels[feature["sample_id"]]
        if any(feature[k] != label[k] for k in ("episode_id", "scenario", "side", "maneuver", "frame_index")):
            raise ValueError("feature/truth metadata mismatch")
        state = ("unknown" if abs(label["signed_clearance_m"]) <= deadband_m
                 else label["state"])
        joined.append({**feature, "truth_state": state})
    predictions = []
    for heldout in ROUTES:
        train = [r for r in joined if r["scenario"] != heldout and r["truth_state"] != "unknown"]
        valid = [r for r in joined if r["scenario"] == heldout]
        if not train or not valid or len({r["truth_state"] for r in train}) != 2:
            raise ValueError("invalid route-held-out fold")
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=False),
                              StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                   max_iter=1000, random_state=17))
        model.fit(np.asarray([vector(r) for r in train], dtype=float),
                  np.asarray([r["truth_state"] == "crossed" for r in train], dtype=int))
        probabilities = model.predict_proba(np.asarray([vector(r) for r in valid], dtype=float))[:, 1]
        for row, probability in zip(valid, probabilities, strict=True):
            # A target-side UFLD slot must exist; other visible slots cannot
            # substitute for the queried boundary on a curve.
            target_slot = "1" if row["side"] == "left" else "2"
            prediction = ("unknown" if row["slots"][target_slot] is None
                          else "crossed" if probability >= 0.5 else "not_crossed")
            predictions.append({"sample_id": row["sample_id"], "episode_id": row["episode_id"],
                                "scenario": row["scenario"], "side": row["side"],
                                "maneuver": row["maneuver"], "frame_index": row["frame_index"],
                                "timestamp_ns": row["timestamp_ns"], "truth_state": row["truth_state"],
                                "prediction": prediction,
                                "probability_crossed": (None if prediction == "unknown" else float(probability)),
                                "reason_codes": (["TARGET_LANE_SLOT_MISSING"] if prediction == "unknown" else [])})
    groups = defaultdict(list)
    for row in predictions:
        groups["overall"].append(row)
        groups[f"route:{row['scenario']}"].append(row)
        groups[f"route_side:{row['scenario']}:{row['side']}"].append(row)
    metrics = {key: score(rows) for key, rows in sorted(groups.items())}
    gate = all(m["coverage"] >= 0.9 and m["f1_on_known"] >= 0.9
               and m["stay_fp_rate"] is not None and m["stay_fp_rate"] <= 0.05
               for key, m in metrics.items() if key.startswith("route_side:"))
    return predictions, {"metrics": metrics, "gate_pass": gate,
                         "decision": "candidate_for_unseen_test" if gate else "no_go_town04_route_holdout"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-carla-geometry-camera-protocol-v1"
            or protocol.get("deadband_m") != 0.05
            or protocol.get("heldout_routes") != list(ROUTES)
            or protocol.get("threshold") != 0.5):
        raise ValueError("locked protocol mismatch")
    truth_path, model_path = Path(protocol["truth_path"]), Path(protocol["model_path"])
    if sha256(truth_path) != protocol["truth_sha256"] or sha256(model_path) != protocol["model_sha256"]:
        raise ValueError("truth/model hash mismatch")
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if truth.get("geometry_known") != 1440 or truth.get("predictor_oracle_access_allowed") is not False:
        raise ValueError("truth contract mismatch")
    capture = Path(protocol["capture_root"])
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((capture / "annotation_inputs").glob("*.json"))]
    if len(records) != 1440:
        raise ValueError("capture coverage mismatch")
    args.output.mkdir(parents=True)
    status = {"schema": "quan-carla-geometry-camera-eval-v1", "status": "incomplete",
              "protocol_sha256": sha256(args.protocol), "truth_sha256": protocol["truth_sha256"],
              "model_sha256": protocol["model_sha256"], "warnings_enabled": False,
              "claim_scope": "Town04 route-held-out CARLA geometry diagnostic; not painted stripe or unseen map"}
    try:
        features = camera_features(records, model_path)
        with (args.output / "camera_features.jsonl").open("x", encoding="utf-8") as stream:
            for row in features:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        predictions, evaluation = evaluate(features, truth)
        with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for row in predictions:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        status.update(status="complete_diagnostic", feature_count=len(features),
                      prediction_count=len(predictions),
                      features_sha256=sha256(args.output / "camera_features.jsonl"),
                      predictions_sha256=sha256(args.output / "predictions.jsonl"), **evaluation)
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.output / "summary.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    print(json.dumps({"status": status["status"], "decision": status["decision"],
                      "overall": status["metrics"]["overall"]}))


if __name__ == "__main__":
    main()
