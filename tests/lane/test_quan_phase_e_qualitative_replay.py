"""Phase E qualitative adapter safety tests."""

import json

import pytest

from adas_baselines.contracts_v2 import FrameRecordV2
from scripts.build_quan_phase_e_qualitative_replay import NUMERIC_FIELDS, adapt


def test_observed_lookahead_is_not_metric_intrusion() -> None:
    record, sidecar = adapt("frame-1", 123, 2, calibration_valid=True, fresh=True)
    assert FrameRecordV2.from_dict(record).contract_version == "2.0"
    assert sidecar["software_state"] == "READY_QUALITATIVE_ONLY"
    assert all(record["lane_position"][field] is None for field in NUMERIC_FIELDS)
    assert record["lane_alert"]["intrusion_cm"] is None
    assert not record["lane_alert"]["audio_allowed"]
    assert not record["lane_alert"]["haptic_allowed"]
    assert "NEAR_FIELD_COVERAGE_UNVERIFIED" in record["lane_position"]["reason_codes"]
    encoded = json.dumps(record, allow_nan=False)
    assert '"correction_to_center_m": null' in encoded
    assert '"left_intrusion_m": null' in encoded


@pytest.mark.parametrize("kwargs,reason", [
    ({"lane_count": 2, "calibration_valid": False, "fresh": True}, "CALIBRATION_INVALID"),
    ({"lane_count": 2, "calibration_valid": True, "fresh": False}, "LANE_STALE"),
    ({"lane_count": 1, "calibration_valid": True, "fresh": True}, "ONE_BOUNDARY_NO_CENTER"),
    ({"lane_count": 2, "calibration_valid": True, "fresh": True, "uncertainty_m": 0.11}, "UNCERTAINTY_ABOVE_10CM"),
])
def test_faults_keep_numeric_null(kwargs: dict, reason: str) -> None:
    record, sidecar = adapt("frame-fault", 123, **kwargs)
    assert reason in record["lane_position"]["reason_codes"]
    assert all(record["lane_position"][field] is None for field in NUMERIC_FIELDS)
    assert not sidecar["metric_warning_allowed"]


def test_invalid_measurement_arguments_rejected() -> None:
    with pytest.raises(ValueError):
        adapt("bad", 1, -1, calibration_valid=True, fresh=True)
