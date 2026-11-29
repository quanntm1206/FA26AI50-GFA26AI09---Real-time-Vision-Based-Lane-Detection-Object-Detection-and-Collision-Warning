from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from adas_baselines.lane.calibration_quality import (
    CalibrationQualityError,
    assess_capture_diversity,
    describe_capture,
    split_calibration_holdout,
    summarize_reprojection_errors,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _board(
    *,
    center: tuple[float, float],
    size: tuple[float, float],
    columns: int = 4,
    rows: int = 3,
    roll_deg: float = 0.0,
    perspective: float = 0.0,
) -> np.ndarray:
    points = []
    angle = math.radians(roll_deg)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    for row in range(rows):
        row_fraction = row / (rows - 1)
        row_width = size[0] * (1.0 + perspective * (row_fraction - 0.5))
        for column in range(columns):
            x = (column / (columns - 1) - 0.5) * row_width
            y = (row_fraction - 0.5) * size[1]
            points.append(
                [
                    center[0] + x * cosine - y * sine,
                    center[1] + x * sine + y * cosine,
                ]
            )
    return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)


def test_describe_capture_extracts_position_scale_roll_and_pitch_bins() -> None:
    descriptor = describe_capture(
        _board(center=(150.0, 120.0), size=(360.0, 240.0), roll_deg=12.0, perspective=0.3),
        image_size=(1000, 800),
        columns=4,
        rows=3,
        thresholds={
            "center_min": 0.35,
            "center_max": 0.65,
            "far_area_ratio_max": 0.04,
            "near_area_ratio_min": 0.08,
            "roll_min_abs_deg": 8.0,
            "pitch_min_abs_log_ratio": 0.1,
        },
    )

    assert descriptor["position_bin"] == "top_left"
    assert descriptor["scale_bin"] == "near"
    assert descriptor["roll_bin"] == "clockwise"
    assert descriptor["pitch_bin"] == "positive"
    assert descriptor["board_area_ratio"] > 0.08


def test_capture_diversity_fails_closed_and_reports_missing_bins() -> None:
    descriptors = [
        {
            "position_bin": "center",
            "scale_bin": "mid",
            "roll_bin": "level",
            "pitch_bin": "neutral",
        }
    ]
    requirements = {
        "required_position_bins": ["center", "top_left"],
        "required_scale_bins": ["near", "far"],
        "required_roll_bins": ["clockwise", "counterclockwise"],
        "required_pitch_bins": ["positive", "negative"],
    }

    report = assess_capture_diversity(descriptors, requirements)

    assert report["status"] == "fail"
    assert report["missing_bins"] == {
        "position": ["top_left"],
        "scale": ["near", "far"],
        "roll": ["clockwise", "counterclockwise"],
        "pitch": ["positive", "negative"],
    }


def test_holdout_split_is_deterministic_and_rejects_insufficient_coverage() -> None:
    records = [{"sha256": f"sha-{index}", "index": index} for index in range(10)]

    calibration_a, holdout_a = split_calibration_holdout(
        records,
        holdout_fraction=0.2,
        minimum_calibration_views=8,
        minimum_holdout_views=2,
    )
    calibration_b, holdout_b = split_calibration_holdout(
        list(reversed(records)),
        holdout_fraction=0.2,
        minimum_calibration_views=8,
        minimum_holdout_views=2,
    )

    assert [item["sha256"] for item in holdout_a] == [item["sha256"] for item in holdout_b]
    assert len(calibration_a) == 8
    assert len(holdout_a) == 2
    with pytest.raises(CalibrationQualityError, match="need at least 10 valid views"):
        split_calibration_holdout(
            records[:9],
            holdout_fraction=0.2,
            minimum_calibration_views=8,
            minimum_holdout_views=2,
        )


def test_reprojection_summary_reports_p95_outliers_and_two_quality_gates() -> None:
    summary = summarize_reprojection_errors(
        [
            {"path": "a.jpg", "error_px": 0.2},
            {"path": "b.jpg", "error_px": 0.4},
            {"path": "c.jpg", "error_px": 0.8},
        ],
        quality_target_px=0.5,
        hard_gate_px=1.0,
        outlier_threshold_px=0.7,
    )

    assert summary["mean_px"] == pytest.approx(1.4 / 3.0)
    assert summary["p95_px"] == pytest.approx(0.76)
    assert summary["quality_target_met"] is True
    assert summary["hard_gate_pass"] is True
    assert summary["outliers"] == [{"path": "c.jpg", "error_px": 0.8}]


def test_a73_protocol_declares_quality_target_hard_gate_and_diversity() -> None:
    protocol = json.loads(
        (REPO_ROOT / "configs" / "lane" / "a73_calibration_protocol.json").read_text(encoding="utf-8")
    )

    assert protocol["schema"] == "quan-a73-calibration-protocol-v1"
    assert protocol["reprojection"]["quality_target_px"] == 0.5
    assert protocol["reprojection"]["hard_gate_px"] == 1.0
    assert protocol["split"]["minimum_calibration_views"] >= 8
    assert protocol["split"]["minimum_holdout_views"] >= 2
    assert set(protocol["capture_diversity"]["required_position_bins"]) >= {
        "center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }
