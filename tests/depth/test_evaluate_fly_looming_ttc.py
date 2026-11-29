from __future__ import annotations

import io

from adas_baselines.depth.looming_ttc_public import PublicTtcSample
from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_ttc import (
    _read_image_grayscale,
    _write_path_safely,
    evaluate_dev_gate,
    select_calibration_by_sequence_cv,
)


def _samples() -> tuple[PublicTtcSample, ...]:
    baseline = {name: 1.2 for name in TTC_METHODS}
    rows = []
    for sequence in range(3):
        for frame in range(4):
            oracle = 1.0 + frame * 0.2
            rows.append(
                PublicTtcSample(
                    sequence_id=f"{sequence:04d}",
                    frame_index=frame + 1,
                    track_id=str(sequence),
                    object_type="Car",
                    distance_m=10.0,
                    oracle_ttc_seconds=oracle,
                    angular_expansion_rate=1.0 / oracle,
                    looming_score=0.8,
                    confidence=0.9,
                    observation_reason="collecting_evidence",
                    baseline_ttc_seconds=baseline,
                    history_first_frame=0,
                    history_last_frame=frame + 1,
                    oracle_first_frame=frame,
                    oracle_last_frame=frame + 2,
                )
            )
    return tuple(rows)


def test_sequence_cv_never_fits_on_held_out_sequence() -> None:
    selection = select_calibration_by_sequence_cv(
        _samples(),
        transforms=("inverse_rate_linear", "inverse_rate_zero_intercept"),
        ridge=1e-6,
    )

    assert selection["selected_transform"] in {
        "inverse_rate_linear",
        "inverse_rate_zero_intercept",
    }
    assert selection["metrics"]["coverage"] == 1.0
    assert set(selection["held_out_sequences"]) == {"0000", "0001", "0002"}
    assert all(
        fold["held_out_sequence"] not in fold["fit_sequences"]
        for fold in selection["folds"]
    )


def test_dev_gate_rejects_missing_statistical_evidence() -> None:
    checks = evaluate_dev_gate(
        candidate_metrics={"finite_count": 250, "coverage": 0.9, "mae_seconds": 0.9, "rmse_seconds": 1.1},
        baseline_metrics={"mae_seconds": 1.0, "rmse_seconds": 1.2},
        sequence_count=10,
        bootstrap={"mae_improvement_ci95": [-0.1, 0.2], "rmse_improvement_ci95": [0.01, 0.3]},
        safety={
            "dangerous_recall_regression_pp": 0.0,
            "false_warning_relative_increase": 0.0,
            "maximum_subgroup_missed_danger_regression_pp": 0.0,
        },
        gates={
            "minimum_finite_events": 200,
            "minimum_sequences": 10,
            "minimum_coverage": 0.8,
            "minimum_mae_improvement_fraction": 0.05,
            "minimum_rmse_improvement_fraction": 0.05,
            "bootstrap_improvement_lower_bound": 0.0,
            "maximum_dangerous_recall_regression_pp": 1.0,
            "maximum_false_warning_relative_increase": 0.1,
            "maximum_subgroup_missed_danger_regression_pp": 5.0,
        },
        reports_present=True,
    )

    assert checks["mae_improvement"] is True
    assert checks["bootstrap_mae_improvement"] is False
    assert checks["passed"] is False


def test_image_reader_supports_unicode_windows_paths(tmp_path) -> None:
    import cv2
    import numpy as np

    image_path = tmp_path / "Đồ án" / "ảnh.png"
    image_path.parent.mkdir()
    encoded_ok, encoded = cv2.imencode(".png", np.full((4, 5), 127, dtype=np.uint8))
    assert encoded_ok
    encoded.tofile(image_path)

    image = _read_image_grayscale(image_path)

    assert image.shape == (4, 5)
    assert int(image[0, 0]) == 127


def test_path_output_falls_back_to_escaped_text_for_legacy_console() -> None:
    payload = io.BytesIO()
    stream = io.TextIOWrapper(payload, encoding="cp1252")

    _write_path_safely("E:/Đồ án/run", stream=stream)
    stream.flush()

    assert b"\\u" in payload.getvalue()
