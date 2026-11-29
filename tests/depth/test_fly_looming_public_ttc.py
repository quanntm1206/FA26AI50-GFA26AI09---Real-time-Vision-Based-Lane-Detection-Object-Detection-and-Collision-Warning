from __future__ import annotations

import json
from pathlib import Path

import pytest

from adas_baselines.depth.looming_ttc_public import (
    PublicTtcSample,
    build_oracle_samples,
    evaluate_ttc_predictions,
    fit_calibration,
    load_public_ttc_protocol,
    parse_kitti_tracking_label_line,
    predict_calibrated_ttc,
)
from adas_baselines.depth.ttc import TTC_METHODS


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "depth" / "fly_looming_v6.yaml"


def test_v6_protocol_locks_disjoint_sequence_splits_and_official_timebase() -> None:
    protocol = load_public_ttc_protocol(CONFIG)

    assert protocol.protocol_version == "v6"
    assert protocol.dt_seconds == 0.1
    assert len(protocol.research_dev_sequences) == 11
    assert len(protocol.sealed_validation_sequences) == 10
    assert set(protocol.research_dev_sequences).isdisjoint(
        protocol.sealed_validation_sequences
    )
    assert protocol.official_sources == (
        "https://www.cvlibs.net/datasets/kitti/eval_tracking.php",
        "https://www.cvlibs.net/datasets/kitti/setup.php",
        "https://www.cvlibs.net/datasets/kitti/raw_data.php",
    )


def test_oracle_uses_centered_gt_while_baselines_use_only_past_history() -> None:
    rows = [
        {
            "sequence_id": "0001",
            "frame_index": index,
            "track_id": "7",
            "object_type": "Car",
            "distance_m": 20.0 - index,
            "lateral_m": 0.0,
            "bbox": [10.0, 10.0, 30.0 + index, 30.0 + index],
            "angular_expansion_rate": 0.1 + index * 0.01,
            "looming_score": 0.5,
            "confidence": 0.8,
            "observation_reason": "collecting_evidence",
        }
        for index in range(8)
    ]

    samples = build_oracle_samples(
        rows,
        dt_seconds=0.1,
        oracle_half_window=1,
        baseline_history_frames=5,
        maximum_ttc_seconds=20.0,
        ego_path_half_width_m=2.5,
    )

    assert samples
    middle = next(sample for sample in samples if sample.frame_index == 4)
    assert middle.oracle_ttc_seconds == pytest.approx(1.6)
    assert middle.history_last_frame == middle.frame_index
    assert middle.oracle_last_frame == middle.frame_index + 1
    assert set(middle.baseline_ttc_seconds) == set(TTC_METHODS)


def test_calibration_is_finite_and_metrics_report_coverage_and_error() -> None:
    samples = tuple(
        PublicTtcSample(
            sequence_id=f"{index % 3:04d}",
            frame_index=index,
            track_id=str(index),
            object_type="Car",
            distance_m=10.0,
            oracle_ttc_seconds=1.0 + index * 0.1,
            angular_expansion_rate=1.0 / (1.0 + index * 0.1),
            looming_score=0.7,
            confidence=0.8,
            observation_reason="collecting_evidence",
            baseline_ttc_seconds={name: 1.2 + index * 0.1 for name in TTC_METHODS},
            history_first_frame=max(0, index - 4),
            history_last_frame=index,
            oracle_first_frame=max(0, index - 1),
            oracle_last_frame=index + 1,
        )
        for index in range(30)
    )

    calibration = fit_calibration(samples, transform="inverse_rate_linear", ridge=1e-6)
    predictions = [predict_calibrated_ttc(calibration, sample) for sample in samples]
    metrics = evaluate_ttc_predictions(samples, predictions)

    assert calibration.transform == "inverse_rate_linear"
    assert metrics["coverage"] == 1.0
    assert metrics["mae_seconds"] < 0.01
    assert metrics["rmse_seconds"] < 0.01


def test_v6_config_does_not_register_experimental_ttc_method() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    assert config["experimental_method_id"] == "looming_time_to_contact_experimental"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert TTC_METHODS == (
        "finite_difference",
        "linear_regression",
        "theil_sen",
        "kalman_constant_velocity",
    )


def test_kitti_tracking_parser_preserves_metric_geometry_and_identity() -> None:
    row = parse_kitti_tracking_label_line(
        "12 7 Car 0.10 1 0.20 100 110 160 180 1.5 1.6 4.2 -0.4 1.2 18.5 0.05",
        sequence_id="0001",
    )

    assert row == {
        "sequence_id": "0001",
        "frame_index": 12,
        "track_id": "7",
        "object_type": "Car",
        "truncation": 0.1,
        "occlusion": 1,
        "bbox": [100.0, 110.0, 160.0, 180.0],
        "bbox_height_px": 70.0,
        "lateral_m": -0.4,
        "distance_m": 18.5,
    }


def test_kitti_tracking_parser_rejects_dontcare_and_malformed_rows() -> None:
    assert (
        parse_kitti_tracking_label_line(
            "0 -1 DontCare -1 -1 -10 1 2 3 4 -1 -1 -1 -1 -1 -1 -1",
            sequence_id="0001",
        )
        is None
    )
    with pytest.raises(ValueError, match="17 fields"):
        parse_kitti_tracking_label_line("0 1 Car", sequence_id="0001")

