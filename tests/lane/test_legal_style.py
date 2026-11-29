import cv2
import numpy as np
import pytest

from adas_baselines.lane.legal_style import (
    TemporalStyleAggregator,
    classify_lane_style,
    extract_style_features,
)


def _lane_image(*, dashed: bool, color: str = "white") -> tuple[np.ndarray, list[list[float]]]:
    image = np.zeros((240, 160, 3), dtype=np.uint8)
    bgr = (255, 255, 255) if color == "white" else (0, 220, 255)
    if dashed:
        for y0 in range(215, 35, -36):
            cv2.line(image, (80, y0), (80, max(25, y0 - 18)), bgr, 9)
    else:
        cv2.line(image, (80, 220), (80, 25), bgr, 9)
    return image, [[80.0, 220.0], [80.0, 25.0]]


@pytest.mark.parametrize(("dashed", "expected"), [(False, "solid"), (True, "dashed")])
def test_h0_classifies_synthetic_lane_style_and_exposes_features(dashed: bool, expected: str) -> None:
    image, points = _lane_image(dashed=dashed)

    prediction = classify_lane_style(image, points)

    assert prediction.style == expected
    assert prediction.confidence >= 0.55
    assert prediction.features.visibility_coverage == pytest.approx(1.0)
    assert prediction.features.occupancy_ratio > 0.2
    if dashed:
        assert prediction.features.present_run_count >= 3
        assert prediction.features.transition_count >= 4
        assert prediction.features.autocorrelation_peak > 0
    else:
        assert prediction.features.longest_present_run_ratio > 0.8


def test_h0_reports_yellow_evidence_without_forcing_uncertain_style() -> None:
    image, points = _lane_image(dashed=False, color="yellow")
    image[80:165] = 0  # remove enough evidence to make the style ambiguous

    prediction = classify_lane_style(image, points)

    assert prediction.color == "yellow"
    assert prediction.features.yellow_evidence > prediction.features.white_evidence
    assert prediction.style == "unknown"
    assert prediction.abstention_reason is not None


def test_h0_abstains_when_lane_has_no_photometric_support() -> None:
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    features = extract_style_features(image, [[60.0, 110.0], [60.0, 10.0]])
    prediction = classify_lane_style(image, [[60.0, 110.0], [60.0, 10.0]])

    assert features.occupancy_ratio == 0
    assert prediction.style == "unknown"
    assert prediction.confidence == 0
    assert prediction.abstention_reason == "insufficient_lane_pixels"


def test_temporal_hysteresis_waits_for_stability_and_rejects_one_frame_toggle() -> None:
    solid_image, points = _lane_image(dashed=False)
    dashed_image, _ = _lane_image(dashed=True)
    solid = classify_lane_style(solid_image, points)
    dashed = classify_lane_style(dashed_image, points)
    temporal = TemporalStyleAggregator(window_seconds=1.5, min_stable_observations=3, switch_confirmations=3)

    first = temporal.update("lane-left", solid, timestamp_s=0.0)
    second = temporal.update("lane-left", solid, timestamp_s=0.2)
    stable = temporal.update("lane-left", solid, timestamp_s=0.4)
    isolated_toggle = temporal.update("lane-left", dashed, timestamp_s=0.6)

    assert first.style == second.style == "unknown"
    assert stable.style == "solid"
    assert stable.time_to_stable_s == pytest.approx(0.4)
    assert isolated_toggle.style == "solid"
    assert isolated_toggle.switched is False

    temporal.update("lane-left", dashed, timestamp_s=0.8)
    switched = temporal.update("lane-left", dashed, timestamp_s=1.0)
    assert switched.style == "dashed"
    assert switched.switched is True


def test_style_extractor_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError, match="at least two"):
        extract_style_features(np.zeros((10, 10, 3), dtype=np.uint8), [[1.0, 1.0]])

