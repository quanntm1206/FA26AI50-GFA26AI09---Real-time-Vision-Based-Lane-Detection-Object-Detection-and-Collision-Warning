import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_android_a73_mvp_config_locks_deadline_and_fail_closed_runtime() -> None:
    config = json.loads(
        (PROJECT_ROOT / "configs/integration/android_a73_mvp.json").read_text(
            encoding="utf-8"
        )
    )

    assert config["deadline"] == "2026-11-15"
    assert config["contract_version"] == "2.0"
    assert config["runtime"]["frame_policy"] == "latest_only"
    assert config["evidence_protocol_version"] == "1.0"
    assert config["runtime"]["minimum_risk_updates_hz_after_30_min"] == 12
    assert config["runtime"]["capture_to_warning_p95_ms_target"] == 200
    assert config["runtime"]["soak_test_minutes"] == 120
    assert config["runtime"]["thermal_throughput_retention_min"] == 0.8
    assert config["models"]["dense_depth"]["packaged_in_apk"] is False
    assert config["safety"]["invalid_calibration"] == "metric_outputs_disabled"
    assert config["safety"]["missing_model_asset"] == "no_placeholder_prediction"
    assert (
        config["safety"]["unpinned_or_mismatched_model_hash"]
        == "metric_outputs_disabled"
    )
    assert config["ui_states"] == [
        "READY",
        "DEGRADED",
        "CALIBRATION_INVALID",
        "THERMAL_LIMITED",
    ]
    assert config["evidence"]["kitti"]["ground_truth_type"] == "dataset"
    assert config["evidence"]["carla"]["ground_truth_type"] == "simulator"
    assert config["evidence"]["a73"]["ground_truth_type"] == "none"
    assert "dense_depth_runtime" in config["scope"]["stretch"]
