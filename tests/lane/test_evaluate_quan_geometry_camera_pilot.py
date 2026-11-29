import pytest

from scripts.evaluate_quan_geometry_camera_pilot import evaluate, score


def test_score_counts_unknown_as_missing_coverage_not_false_negative():
    rows = [{"truth_state": "crossed", "prediction": "unknown", "maneuver": "cross_return"},
            {"truth_state": "not_crossed", "prediction": "not_crossed", "maneuver": "stay"}]
    result = score(rows)
    assert result["coverage"] == 0.5
    assert result["fn"] == 0
    assert result["stay_fp_rate"] == 0


def test_route_holdout_uses_target_slot_and_deadband():
    features, labels = [], []
    for scenario in ("curve", "slope", "straight"):
        for side in ("left", "right"):
            for frame, clearance in enumerate((0.3, -0.3, 0.01)):
                sample = f"{scenario}__{side}__f{frame:03d}"
                slots = {str(i): {"x_norm": 0.8 if clearance < 0 else 0.2,
                                  "y_px": 589, "visible_rows": 10} for i in range(4)}
                if scenario == "curve" and side == "left" and frame == 1:
                    slots["1"] = None
                feature = {"sample_id": sample, "episode_id": f"{scenario}__{side}",
                           "scenario": scenario, "side": side,
                           "maneuver": "stay" if frame == 0 else "cross_return",
                           "frame_index": frame, "timestamp_ns": frame,
                           "image_sha256": "a" * 64, "slots": slots}
                features.append(feature)
                labels.append({**{k: feature[k] for k in
                                  ("sample_id", "episode_id", "scenario", "side", "maneuver", "frame_index")},
                               "state": "crossed" if clearance < 0 else "not_crossed",
                               "signed_clearance_m": clearance})
    truth = {"schema": "quan-carla-geometry-truth-sidecar-v1", "rows": labels}
    predictions, report = evaluate(features, truth)
    assert len(predictions) == len(features)
    assert next(r for r in predictions if r["sample_id"] == "curve__left__f001")["prediction"] == "unknown"
    assert sum(r["truth_state"] == "unknown" for r in predictions) == 6
    assert report["metrics"]["overall"]["coverage"] < 1
    with pytest.raises(ValueError, match="locked"):
        evaluate(features, truth, deadband_m=0)
