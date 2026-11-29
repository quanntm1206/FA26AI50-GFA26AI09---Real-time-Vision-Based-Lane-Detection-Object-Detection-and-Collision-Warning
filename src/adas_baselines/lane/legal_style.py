"""Deterministic lane-marking appearance features and temporal smoothing.

This module is a sidecar to frozen lane geometry. It never changes lane
polylines and deliberately abstains when photometric evidence is weak.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Sequence

import cv2
import numpy as np


STYLE_LABELS = ("solid", "dashed")


@dataclass(frozen=True, slots=True)
class StyleFeatures:
    sample_count: int
    valid_sample_count: int
    visibility_coverage: float
    occupancy_ratio: float
    present_run_count: int
    gap_run_count: int
    mean_present_run_ratio: float
    longest_present_run_ratio: float
    mean_gap_run_ratio: float
    transition_count: int
    transition_rate: float
    autocorrelation_peak: float
    autocorrelation_lag: int | None
    white_evidence: float
    yellow_evidence: float

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StylePrediction:
    style: str
    confidence: float
    color: str
    color_confidence: float
    abstention_reason: str | None
    features: StyleFeatures
    solid_score: float
    dashed_score: float

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["features"] = self.features.to_dict()
        return value


@dataclass(frozen=True, slots=True)
class TemporalStylePrediction:
    style: str
    confidence: float
    stable: bool
    switched: bool
    observations: int
    time_to_stable_s: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image must be a non-empty BGR array")


def _resample_polyline(points: Sequence[Sequence[float]], count: int) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2:
        raise ValueError("polyline must contain at least two x/y points")
    if not np.isfinite(values).all():
        raise ValueError("polyline coordinates must be finite")
    segments = np.linalg.norm(np.diff(values, axis=0), axis=1)
    total = float(segments.sum())
    if total <= 0:
        raise ValueError("polyline must have non-zero length")
    cumulative = np.concatenate(([0.0], np.cumsum(segments)))
    targets = np.linspace(0.0, total, count)
    return np.column_stack(
        (
            np.interp(targets, cumulative, values[:, 0]),
            np.interp(targets, cumulative, values[:, 1]),
        )
    )


def _runs(values: Sequence[bool], target: bool) -> list[int]:
    lengths: list[int] = []
    current = 0
    for value in values:
        if value is target:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def _periodicity(values: Sequence[bool]) -> tuple[float, int | None]:
    signal = np.asarray(values, dtype=np.float64)
    if signal.size < 8 or float(signal.std()) < 1e-9:
        return 0.0, None
    centered = signal - signal.mean()
    denominator = float(np.dot(centered, centered))
    candidates: list[tuple[float, int]] = []
    for lag in range(2, max(3, signal.size // 2 + 1)):
        correlation = float(np.dot(centered[:-lag], centered[lag:]) / denominator)
        candidates.append((correlation, lag))
    peak, lag = max(candidates, default=(0.0, 0))
    return max(0.0, min(1.0, peak)), lag or None


def extract_style_features(
    image: np.ndarray,
    points: Sequence[Sequence[float]],
    *,
    sample_count: int = 64,
    patch_radius: int = 2,
    support_threshold: float = 0.08,
) -> StyleFeatures:
    """Measure lane-pixel occupancy, fragmentation, periodicity, and color."""

    _validate_image(image)
    if sample_count < 8:
        raise ValueError("sample_count must be at least 8")
    if patch_radius < 1:
        raise ValueError("patch_radius must be positive")
    if not 0 < support_threshold < 1:
        raise ValueError("support_threshold must be between zero and one")

    samples = _resample_polyline(points, sample_count)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    occupancy: list[bool] = []
    white_ratios: list[float] = []
    yellow_ratios: list[float] = []

    for x, y in samples:
        xi, yi = int(round(float(x))), int(round(float(y)))
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            continue
        x0, x1 = max(0, xi - patch_radius), min(width, xi + patch_radius + 1)
        y0, y1 = max(0, yi - patch_radius), min(height, yi + patch_radius + 1)
        patch = hsv[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        yellow = (patch[..., 0] >= 12) & (patch[..., 0] <= 42) & (patch[..., 1] >= 70) & (patch[..., 2] >= 90)
        white = (patch[..., 1] <= 80) & (patch[..., 2] >= 150)
        yellow_ratio = float(yellow.mean())
        white_ratio = float(white.mean())
        yellow_ratios.append(yellow_ratio)
        white_ratios.append(white_ratio)
        occupancy.append(max(yellow_ratio, white_ratio) >= support_threshold)

    valid = len(occupancy)
    visibility = valid / sample_count
    occupied = sum(occupancy)
    occupancy_ratio = occupied / valid if valid else 0.0
    present_runs = _runs(occupancy, True)
    gap_runs = _runs(occupancy, False)
    transitions = sum(left != right for left, right in zip(occupancy, occupancy[1:]))
    transition_rate = transitions / max(1, valid - 1)
    periodicity, lag = _periodicity(occupancy)

    return StyleFeatures(
        sample_count=sample_count,
        valid_sample_count=valid,
        visibility_coverage=round(visibility, 6),
        occupancy_ratio=round(occupancy_ratio, 6),
        present_run_count=len(present_runs),
        gap_run_count=len(gap_runs),
        mean_present_run_ratio=round((sum(present_runs) / len(present_runs) / valid) if present_runs and valid else 0.0, 6),
        longest_present_run_ratio=round((max(present_runs) / valid) if present_runs and valid else 0.0, 6),
        mean_gap_run_ratio=round((sum(gap_runs) / len(gap_runs) / valid) if gap_runs and valid else 0.0, 6),
        transition_count=transitions,
        transition_rate=round(transition_rate, 6),
        autocorrelation_peak=round(periodicity, 6),
        autocorrelation_lag=lag,
        white_evidence=round(float(np.mean(white_ratios)) if white_ratios else 0.0, 6),
        yellow_evidence=round(float(np.mean(yellow_ratios)) if yellow_ratios else 0.0, 6),
    )


def classify_style_features(
    features: StyleFeatures,
    *,
    min_visibility: float = 0.65,
    min_occupancy: float = 0.15,
    min_confidence: float = 0.55,
) -> StylePrediction:
    """Classify extracted features while preserving an explicit unknown class."""

    if not 0 <= min_visibility <= 1 or not 0 <= min_occupancy <= 1 or not 0 <= min_confidence <= 1:
        raise ValueError("classification thresholds must be within [0, 1]")
    color_total = features.white_evidence + features.yellow_evidence
    if color_total <= 1e-9:
        color, color_confidence = "unknown", 0.0
    else:
        color = "white" if features.white_evidence >= features.yellow_evidence else "yellow"
        color_confidence = abs(features.white_evidence - features.yellow_evidence) / color_total

    transition_strength = min(1.0, features.transition_count / 8.0)
    occupancy_band = max(0.0, 1.0 - abs(features.occupancy_ratio - 0.5) / 0.5)
    gap_balance = min(1.0, features.mean_gap_run_ratio / 0.12)
    solid_score = (
        0.50 * features.occupancy_ratio
        + 0.35 * features.longest_present_run_ratio
        + 0.15 * (1.0 - transition_strength)
    )
    dashed_score = (
        0.25 * occupancy_band
        + 0.25 * transition_strength
        + 0.30 * features.autocorrelation_peak
        + 0.20 * gap_balance
    )
    solid_score = max(0.0, min(1.0, solid_score))
    dashed_score = max(0.0, min(1.0, dashed_score))

    reason: str | None = None
    style = "unknown"
    confidence = max(solid_score, dashed_score)
    if features.visibility_coverage < min_visibility:
        reason = "insufficient_visibility"
    elif features.occupancy_ratio < min_occupancy or color_total < 0.01:
        reason = "insufficient_lane_pixels"
        confidence = 0.0
    elif features.occupancy_ratio >= 0.72 and features.longest_present_run_ratio >= 0.55:
        style, confidence = "solid", solid_score
    elif features.present_run_count >= 3 and features.transition_count >= 4 and 0.18 <= features.occupancy_ratio <= 0.88:
        style, confidence = "dashed", dashed_score
    else:
        reason = "ambiguous_run_pattern"

    if style != "unknown" and confidence < min_confidence:
        style = "unknown"
        reason = "low_confidence"
    if style == "unknown" and reason is None:
        reason = "low_confidence"
    return StylePrediction(
        style=style,
        confidence=round(confidence, 6),
        color=color,
        color_confidence=round(color_confidence, 6),
        abstention_reason=reason,
        features=features,
        solid_score=round(solid_score, 6),
        dashed_score=round(dashed_score, 6),
    )


def classify_lane_style(
    image: np.ndarray,
    points: Sequence[Sequence[float]],
    **feature_options: int | float,
) -> StylePrediction:
    """Extract deterministic H0 features and classify one frozen polyline."""

    return classify_style_features(extract_style_features(image, points, **feature_options))


@dataclass(slots=True)
class _TrackState:
    history: deque[tuple[float, StylePrediction]]
    first_known_timestamp: float | None = None
    stable_style: str = "unknown"
    stable_since: float | None = None
    pending_style: str | None = None
    pending_count: int = 0


class TemporalStyleAggregator:
    """Windowed confidence voting with confirmation-based hysteresis."""

    def __init__(
        self,
        *,
        window_seconds: float = 1.0,
        min_stable_observations: int = 3,
        switch_confirmations: int = 3,
        switch_margin: float = 0.10,
    ) -> None:
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if min_stable_observations < 1 or switch_confirmations < 1:
            raise ValueError("observation counts must be positive")
        if not 0 <= switch_margin <= 1:
            raise ValueError("switch_margin must be within [0, 1]")
        self.window_seconds = float(window_seconds)
        self.min_stable_observations = min_stable_observations
        self.switch_confirmations = switch_confirmations
        self.switch_margin = switch_margin
        self._tracks: dict[str, _TrackState] = {}

    def update(self, track_id: str, prediction: StylePrediction, *, timestamp_s: float) -> TemporalStylePrediction:
        if not isinstance(track_id, str) or not track_id.strip():
            raise ValueError("track_id must be a non-empty string")
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        state = self._tracks.setdefault(track_id, _TrackState(deque()))
        if state.history and timestamp_s < state.history[-1][0]:
            raise ValueError("timestamps must be monotonic per track")
        state.history.append((float(timestamp_s), prediction))
        cutoff = timestamp_s - self.window_seconds
        while state.history and state.history[0][0] < cutoff:
            state.history.popleft()

        known = [(time, item) for time, item in state.history if item.style in STYLE_LABELS]
        if prediction.style in STYLE_LABELS and state.first_known_timestamp is None:
            state.first_known_timestamp = float(timestamp_s)
        weights = {label: sum(item.confidence for _, item in known if item.style == label) for label in STYLE_LABELS}
        counts = {label: sum(item.style == label for _, item in known) for label in STYLE_LABELS}
        candidate = max(STYLE_LABELS, key=lambda label: weights[label]) if known else "unknown"
        total_weight = sum(weights.values())
        candidate_confidence = weights.get(candidate, 0.0) / total_weight if total_weight else 0.0
        switched = False

        if state.stable_style == "unknown":
            if counts.get(candidate, 0) >= self.min_stable_observations:
                state.stable_style = candidate
                state.stable_since = float(timestamp_s)
                state.pending_style = None
                state.pending_count = 0
        elif prediction.style == state.stable_style or prediction.style == "unknown":
            state.pending_style = None
            state.pending_count = 0
        else:
            if state.pending_style == prediction.style:
                state.pending_count += 1
            else:
                state.pending_style = prediction.style
                state.pending_count = 1
            stable_weight = weights.get(state.stable_style, 0.0)
            pending_weight = weights.get(state.pending_style, 0.0)
            enough_margin = total_weight > 0 and (pending_weight - stable_weight) / total_weight >= self.switch_margin
            strongly_preferred = state.pending_count >= 2 and enough_margin
            if state.pending_count >= self.switch_confirmations or strongly_preferred:
                state.stable_style = state.pending_style
                state.stable_since = float(timestamp_s)
                state.pending_style = None
                state.pending_count = 0
                switched = True

        output_style = state.stable_style
        output_confidence = weights.get(output_style, 0.0) / total_weight if output_style in STYLE_LABELS and total_weight else 0.0
        time_to_stable = None
        if output_style in STYLE_LABELS and state.first_known_timestamp is not None and state.stable_since is not None:
            time_to_stable = max(0.0, state.stable_since - state.first_known_timestamp)
        return TemporalStylePrediction(
            style=output_style,
            confidence=round(output_confidence, 6),
            stable=output_style in STYLE_LABELS,
            switched=switched,
            observations=len(known),
            time_to_stable_s=round(time_to_stable, 6) if time_to_stable is not None else None,
        )

    def reset(self, track_id: str | None = None) -> None:
        if track_id is None:
            self._tracks.clear()
        else:
            self._tracks.pop(track_id, None)
