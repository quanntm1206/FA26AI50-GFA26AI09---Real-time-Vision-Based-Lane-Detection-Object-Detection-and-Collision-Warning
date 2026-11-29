"""Research-only guardrails: event calibration must not invent missing lanes."""

from __future__ import annotations

import numpy as np

from scripts import research_lane_event_calibration as pilot


def test_slot_features_abstain_when_model_predicts_no_lane():
    logits = np.full((1, 201, 18, 4), -10.0, dtype=np.float32)
    logits[:, 200] = 10.0
    assert pilot.slot_features(logits, width=1640, height=590, minimum_y=449) == {
        "0": None, "1": None, "2": None, "3": None,
    }


def test_event_calibration_uses_training_events_and_abstains_on_missing_feature():
    rows = []
    for scenario in ("curve", "straight", "slope"):
        for frame in range(12):
            rows.append({"seed": 201, "side": "left", "scenario": scenario,
                         "maneuver": "cross", "frame_index": frame,
                         "sample_id": f"{scenario}-{frame}",
                         "gt_m": 0.06 if frame >= 10 else 0.0,
                         "feature": 0.8 if frame >= 10 else 0.2})
    calibrated = pilot.calibrate(rows, "left")
    assert calibrated["status"] == "ready"
    assert calibrated["threshold_x_norm"] == 0.8
    assert calibrated["direction"] == "greater_equal"
    assert pilot.classify(None, calibrated) is None
    assert pilot.classify(0.7, calibrated) is False
    assert pilot.classify(0.8, calibrated) is True


def test_too_few_event_anchors_and_unknown_positive_are_fail_closed():
    rows = [{"seed": 201, "side": "right", "scenario": "curve", "maneuver": "cross",
             "frame_index": 0, "sample_id": "curve-0", "gt_m": 0.06, "feature": None}]
    calibration = pilot.calibrate(rows, "right")
    assert calibration["status"] == "incomplete"
    assert pilot.classify(0.8, calibration) is None
    metrics = pilot.score([{"gt_m": 0.06, "feature": None, "maneuver": "cross"},
                           {"gt_m": 0.0, "feature": 0.8, "maneuver": "stay"}], calibration)
    assert metrics["coverage"] == 0.0
    assert metrics["fn"] == 1
    assert metrics["stay_fp_rate"] == 0.0
