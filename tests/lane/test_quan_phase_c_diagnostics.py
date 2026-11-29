"""Phase C diagnostics regressions; external development evidence is opt-in."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from adas_baselines.lane.curve_geometry import crossing_at_five_cm, footprint_clearance_to_boundary
from scripts.decompose_quan_carla_predicted import summarize


def test_decomposition_counts_unknown_crossings_as_false_negatives() -> None:
    rows = [{
        "p0_ground_truth_intrusion_m": 0.10,
        "p4_predicted_intrusion_m": None,
        "p1_decoded_lane_count": 0,
        "p1_nearest_pixel_error_px": None,
        "p2_nearest_ground_lateral_error_m": None,
        "p3_pair_available": False,
        "p3_correct_pair": False,
    }]
    result = summarize(rows)
    assert result["p4_unknown_rate"] == 1
    assert result["p4_crossing_fn"] == 1
    assert result["p4_intrusion_mae_m"] is None
    assert result["p4_crossing_f1"] is None


def test_development_before_after_fixtures_when_supplied() -> None:
    fixture_path = os.environ.get("ADAS_PHASE_C_FIXTURES")
    if not fixture_path:
        pytest.skip("Set ADAS_PHASE_C_FIXTURES for external development evidence replay")
    payload = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    assert payload["split_role"] == "development"
    assert len(payload["cases"]) >= 5
    for case in payload["cases"]:
        source = Path(case["source_record"])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == case["source_sha256"]
        assert case["after_abs_error_m"] <= case["before_abs_error_m"]
        source_record = json.loads(source.read_text(encoding="utf-8"))
        side = source_record["side"]
        corrected = -footprint_clearance_to_boundary(
            case["boundary_lane_local_xy_m"], case["footprint_lane_local_xy_m"], side=side
        )
        assert corrected == pytest.approx(case["after_intrusion_m"], abs=1e-8)
        assert crossing_at_five_cm(corrected) == case["crossing_after"]
