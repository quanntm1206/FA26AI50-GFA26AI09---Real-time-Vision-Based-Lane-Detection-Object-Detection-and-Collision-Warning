"""Clean-room image-only looming cue for conservative ADAS warning fusion.

The implementation follows high-level biological motion-detector descriptions:
ON/OFF temporal channels feed cardinal correlation detectors, opposing cardinal
responses form a radial population vote, and a leaky GF-like state requires an
exact rolling three-of-five consensus before emitting a qualitative cue.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from numbers import Real
import time
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in minimal installations.
    np = None  # type: ignore[assignment]


Bounds = tuple[float, float, float, float]
Frame = Sequence[Sequence[object]]
_DIRECTIONS = ("right", "left", "up", "down")


@dataclass(frozen=True, slots=True)
class LoomingObservation:
    timestamp_seconds: float
    track_id: str | None
    looming_score: float
    confidence: float
    angular_expansion_rate: float | None
    in_ego_path: bool | None
    reason: str

    def __post_init__(self) -> None:
        _require_real("timestamp_seconds", self.timestamp_seconds, minimum=0.0)
        if self.track_id is not None and (
            not isinstance(self.track_id, str) or not self.track_id.strip()
        ):
            raise TypeError("track_id must be a non-empty string or null")
        _require_real("looming_score", self.looming_score, minimum=0.0, maximum=1.0)
        _require_real("confidence", self.confidence, minimum=0.0, maximum=1.0)
        if self.angular_expansion_rate is not None:
            _require_real("angular_expansion_rate", self.angular_expansion_rate)
        _require_tristate("in_ego_path", self.in_ego_path)
        if not isinstance(self.reason, str) or not self.reason:
            raise TypeError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class LoomingFusionDecision:
    base_warning: str
    fused_warning: str
    qualitative_only: bool
    cue_agreement: str
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("base_warning", self.base_warning),
            ("fused_warning", self.fused_warning),
            ("cue_agreement", self.cue_agreement),
        ):
            if not isinstance(value, str) or not value:
                raise TypeError(f"{name} must be a non-empty string")
        if type(self.qualitative_only) is not bool:
            raise TypeError("qualitative_only must be boolean")
        if not isinstance(self.reason_codes, tuple) or not self.reason_codes:
            raise TypeError("reason_codes must be a non-empty tuple")
        if any(not isinstance(code, str) or not code for code in self.reason_codes):
            raise TypeError("reason_codes must contain non-empty strings")


@dataclass(frozen=True, slots=True)
class LoomingScoreDiagnostics:
    """Immutable evidence snapshot for the most recent region score."""

    interior_expansion: float
    interior_contraction: float
    surround_expansion: float
    surround_contraction: float
    residual_expansion: float
    normalized_drive: float
    population_support: float
    directional_confidence: float
    gf_accumulator: float
    current_positive: bool
    score_threshold_passed: bool
    confidence_threshold_passed: bool
    persistence_threshold_passed: bool
    ego_translation_x: float = 0.0
    ego_translation_y: float = 0.0
    ego_rotation_rate: float = 0.0
    ego_motion_inlier_fraction: float = 0.0
    ego_motion_valid: bool = False
    raw_radial_expansion: float = 0.0
    compensated_radial_expansion: float = 0.0
    residual_rotation_score: float = 0.0
    abstention_reason: str | None = "disabled_v1"

    def __post_init__(self) -> None:
        for name in (
            "interior_expansion",
            "interior_contraction",
            "surround_expansion",
            "surround_contraction",
            "residual_expansion",
            "normalized_drive",
            "population_support",
            "directional_confidence",
            "gf_accumulator",
            "ego_motion_inlier_fraction",
            "raw_radial_expansion",
            "compensated_radial_expansion",
            "residual_rotation_score",
        ):
            _require_real(name, getattr(self, name), minimum=0.0, maximum=1.0)
        for name in ("ego_translation_x", "ego_translation_y", "ego_rotation_rate"):
            _require_real(name, getattr(self, name))
        for name in (
            "current_positive",
            "score_threshold_passed",
            "confidence_threshold_passed",
            "persistence_threshold_passed",
            "ego_motion_valid",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if self.abstention_reason is not None and (
            not isinstance(self.abstention_reason, str) or not self.abstention_reason
        ):
            raise TypeError("abstention_reason must be a non-empty string or null")


@dataclass(frozen=True, slots=True)
class LoomingConfig:
    width: int = 200
    height: int = 150
    motion_search_radius: int = 4
    temporal_time_constant_seconds: float = 0.05
    minimum_delta_seconds: float = 1e-5
    temporal_threshold: float = 1.0 / 255.0
    emd_response_threshold: float = 0.002
    receptive_field_radius_normalized: float = 0.08
    surround_margin_ratio: float = 0.75
    surround_subtraction_gain: float = 1.0
    high_score_threshold: float = 0.24
    minimum_confidence: float = 0.12
    persistence_window: int = 5
    persistence_required: int = 3
    accumulator_decay_per_second: float = 0.8
    accumulator_gain: float = 0.7
    refractory_seconds: float = 1.0
    max_frame_gap_seconds: float = 0.75
    global_roi_width_fraction: float = 0.40
    global_roi_top_fraction: float = 0.30
    global_roi_bottom_fraction: float = 0.95
    use_multiplicative_integration: bool = True
    use_population_voting: bool = True
    use_gf_accumulation: bool = True
    use_local_surround_normalization: bool = True
    use_optical_flow_divergence: bool = False
    confidence_model: str = "legacy_v1"
    photometric_normalization: str = "disabled"
    photometric_static_tolerance: float = 1.0 / 255.0
    photometric_minimum_shift: float = 0.10

    def __post_init__(self) -> None:
        for name in ("width", "height", "motion_search_radius", "persistence_window", "persistence_required"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.width <= 2 or self.height <= 2:
            raise ValueError("retina dimensions must exceed two pixels")
        if self.motion_search_radius <= 0:
            raise ValueError("motion_search_radius must be positive")
        if self.persistence_window != 5 or self.persistence_required not in {2, 3, 5}:
            raise ValueError("persistence must use a 5-frame window and require 2, 3, or 5 votes")
        _require_real(
            "temporal_time_constant_seconds",
            self.temporal_time_constant_seconds,
            minimum=0.0,
        )
        _require_real("minimum_delta_seconds", self.minimum_delta_seconds, minimum=0.0)
        if self.temporal_time_constant_seconds == 0.0 or self.minimum_delta_seconds == 0.0:
            raise ValueError("temporal time constant and minimum delta must be positive")
        for name in ("temporal_threshold", "emd_response_threshold"):
            _require_real(name, getattr(self, name), minimum=0.0)
        _require_real(
            "receptive_field_radius_normalized",
            self.receptive_field_radius_normalized,
            minimum=0.0,
            maximum=0.5,
        )
        if self.receptive_field_radius_normalized == 0.0:
            raise ValueError("receptive_field_radius_normalized must be positive")
        for name in ("surround_margin_ratio", "surround_subtraction_gain"):
            _require_real(name, getattr(self, name), minimum=0.0)
        if self.surround_margin_ratio == 0.0:
            raise ValueError("surround_margin_ratio must be positive")
        _require_real("high_score_threshold", self.high_score_threshold, minimum=0.0, maximum=1.0)
        _require_real("minimum_confidence", self.minimum_confidence, minimum=0.0, maximum=1.0)
        if self.high_score_threshold == 0.0 or self.minimum_confidence == 0.0:
            raise ValueError("score and confidence thresholds must be positive")
        if not isinstance(self.confidence_model, str):
            raise TypeError("confidence_model must be a string")
        if self.confidence_model not in {"legacy_v1", "residual_directional_v2"}:
            raise ValueError(
                "confidence_model must be legacy_v1 or residual_directional_v2"
            )
        if self.photometric_normalization not in {
            "disabled",
            "global_median_shift_v4",
            "selective_global_median_shift_v5",
        }:
            raise ValueError(
                "photometric_normalization must be disabled, global_median_shift_v4, "
                "or selective_global_median_shift_v5"
            )
        _require_real(
            "photometric_static_tolerance",
            self.photometric_static_tolerance,
            minimum=0.0,
            maximum=1.0,
        )
        _require_real(
            "photometric_minimum_shift",
            self.photometric_minimum_shift,
            minimum=0.0,
            maximum=1.0,
        )
        for name in (
            "accumulator_decay_per_second",
            "accumulator_gain",
            "refractory_seconds",
            "max_frame_gap_seconds",
        ):
            _require_real(name, getattr(self, name), minimum=0.0)
        if self.accumulator_gain == 0.0 or self.max_frame_gap_seconds == 0.0:
            raise ValueError("accumulator_gain and max_frame_gap_seconds must be positive")
        for name in (
            "global_roi_width_fraction",
            "global_roi_top_fraction",
            "global_roi_bottom_fraction",
        ):
            _require_real(name, getattr(self, name), minimum=0.0, maximum=1.0)
        if not 0.0 < self.global_roi_width_fraction < 1.0:
            raise ValueError("global_roi_width_fraction must be in (0, 1)")
        if not 0.0 <= self.global_roi_top_fraction < self.global_roi_bottom_fraction <= 1.0:
            raise ValueError("global ROI vertical fractions must be ordered in [0, 1]")
        for name in (
            "use_multiplicative_integration",
            "use_population_voting",
            "use_gf_accumulation",
            "use_local_surround_normalization",
            "use_optical_flow_divergence",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")


@dataclass(slots=True)
class _CueState:
    accumulator: float = 0.0
    confidence_numerator: float = 0.0
    confidence_denominator: float = 0.0
    history: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    refractory_until: float = -math.inf
    last_timestamp: float | None = None
    last_frame_index: int | None = None
    last_bounds_area: int | None = None
    last_observation: LoomingObservation | None = None


@dataclass(frozen=True, slots=True)
class _MotionField:
    right: Any
    left: Any
    up: Any
    down: Any
    delta_seconds: float


@dataclass(frozen=True, slots=True)
class _RadialEvidence:
    expansion: float
    contraction: float
    population_vote: float
    confidence: float


@dataclass(frozen=True, slots=True)
class _EgoMotionEstimate:
    translation_x: float
    translation_y: float
    rotation: float
    inlier_fraction: float
    residual_rotation_score: float
    valid: bool
    abstention_reason: str | None


class LoomingDetector:
    """Stateful detector that computes one reusable motion field per frame."""

    def __init__(self, config: LoomingConfig | None = None) -> None:
        if config is not None and not isinstance(config, LoomingConfig):
            raise TypeError("config must be LoomingConfig or null")
        self.config = config or LoomingConfig()
        self.compute_backend = "numpy" if np is not None else "python"
        self.lplc2_radius_pixels = max(
            1,
            round(
                self.config.receptive_field_radius_normalized
                * min(self.config.width, self.config.height)
            ),
        )
        self.last_temporal_alpha = 0.0
        self.last_motion_method = "none"
        self.last_photometric_shift = 0.0
        self.last_photometric_residual = math.inf
        self.last_photometric_static = False
        self.last_stage_timings_ms = {
            "preprocess": 0.0,
            "emd": 0.0,
            "lplc2": 0.0,
            "gf": 0.0,
        }
        self.motion_computation_count = 0
        self._source_width = self.config.width
        self._source_height = self.config.height
        self._timestamp: float | None = None
        self._frame_index = -1
        self._previous_timestamp: float | None = None
        self._previous_luminance_median: float | None = None
        self._previous_raw_frame: Any | None = None
        self._photometric_domain_active = False
        self._previous_frame: Any | None = None
        self._filtered_on: Any | None = None
        self._filtered_off: Any | None = None
        self._motion: _MotionField | None = None
        self._pooled_motion: _MotionField | None = None
        self._ego_motion_cache: dict[tuple[int, int, int, int], _EgoMotionEstimate] = {}
        self._states: dict[object, _CueState] = {}
        self._global_observation: LoomingObservation | None = None
        self._region_cache: dict[tuple[object, ...], LoomingObservation] = {}
        self._score_diagnostics: dict[object, LoomingScoreDiagnostics] = {}

    def reset(self) -> None:
        self.motion_computation_count = 0
        self._timestamp = None
        self._frame_index = -1
        self._reset_temporal(reset_states=True)
        self._global_observation = None
        self._region_cache.clear()
        self._score_diagnostics.clear()

    def update(
        self,
        frame: Frame,
        timestamp_seconds: float,
        *,
        camera_valid: bool = True,
        in_ego_path: bool | None = None,
    ) -> LoomingObservation:
        """Accept one frame and compute at most one full-frame EMD field."""
        timestamp = _timestamp(timestamp_seconds)
        if type(camera_valid) is not bool:
            raise TypeError("camera_valid must be boolean")
        _require_tristate("in_ego_path", in_ego_path)
        if self._timestamp is not None and timestamp <= self._timestamp:
            raise ValueError("frame timestamps must be strictly increasing")
        self._timestamp = timestamp
        self._frame_index += 1
        self._region_cache.clear()
        self._score_diagnostics.clear()
        self._ego_motion_cache.clear()
        self.last_stage_timings_ms = {
            "preprocess": 0.0,
            "emd": 0.0,
            "lplc2": 0.0,
            "gf": 0.0,
        }
        self.last_photometric_shift = 0.0
        self.last_photometric_residual = math.inf
        self.last_photometric_static = False

        if not camera_valid:
            return self._invalidate(timestamp, in_ego_path, "invalid_camera")
        preprocess_started = time.perf_counter_ns()
        try:
            retina, source_width, source_height = _to_retina(frame, self.config)
        except (TypeError, ValueError, OverflowError):
            return self._invalidate(timestamp, in_ego_path, "invalid_camera")
        self.last_stage_timings_ms["preprocess"] = _elapsed_ms(preprocess_started)
        self._source_width = source_width
        self._source_height = source_height
        raw_retina = retina
        raw_luminance_median = _frame_median(raw_retina)
        if self.config.photometric_normalization == "global_median_shift_v4":
            retina = _center_global_median(raw_retina, raw_luminance_median)
            if self._previous_frame is not None and self._previous_luminance_median is not None:
                self.last_photometric_shift = abs(
                    raw_luminance_median - self._previous_luminance_median
                )
                self.last_photometric_residual = _mean_absolute_difference(
                    self._previous_frame, retina
                )
                self.last_photometric_static = (
                    self.last_photometric_shift
                    >= self.config.photometric_minimum_shift
                    and self.last_photometric_residual
                    <= self.config.photometric_static_tolerance
                )
        elif (
            self.config.photometric_normalization
            == "selective_global_median_shift_v5"
            and self._previous_raw_frame is not None
            and self._previous_luminance_median is not None
        ):
            previous_centered = _center_global_median(
                self._previous_raw_frame, self._previous_luminance_median
            )
            current_centered = _center_global_median(
                raw_retina, raw_luminance_median
            )
            self.last_photometric_shift = abs(
                raw_luminance_median - self._previous_luminance_median
            )
            self.last_photometric_residual = _mean_absolute_difference(
                previous_centered, current_centered
            )
            self.last_photometric_static = (
                self.last_photometric_shift
                >= self.config.photometric_minimum_shift
                and self.last_photometric_residual
                <= self.config.photometric_static_tolerance
            )
            if self.last_photometric_static:
                self._previous_frame = previous_centered
                retina = current_centered
            else:
                self._previous_frame = self._previous_raw_frame
                retina = raw_retina
            if self._photometric_domain_active != self.last_photometric_static:
                zeros = _zeros_like(retina)
                self._filtered_on = zeros
                self._filtered_off = zeros.copy() if np is not None else zeros
            self._photometric_domain_active = self.last_photometric_static

        if self._previous_timestamp is not None:
            delta_seconds = timestamp - self._previous_timestamp
            if delta_seconds < self.config.minimum_delta_seconds:
                self._reset_temporal(reset_states=True)
                self._prime(
                    retina, timestamp, raw_luminance_median, raw_retina=raw_retina
                )
                self._global_observation = self._unknown(
                    timestamp, None, in_ego_path, "invalid_timestamp_delta"
                )
                return self._global_observation
            if delta_seconds > self.config.max_frame_gap_seconds:
                self._reset_temporal(reset_states=True)
                self._prime(
                    retina, timestamp, raw_luminance_median, raw_retina=raw_retina
                )
                self._global_observation = self._unknown(
                    timestamp, None, in_ego_path, "timestamp_gap"
                )
                return self._global_observation

        if self._previous_frame is None or self._previous_timestamp is None:
            self._prime(
                retina, timestamp, raw_luminance_median, raw_retina=raw_retina
            )
            path_reason = _global_path_reason(in_ego_path)
            self._global_observation = self._unknown(
                timestamp,
                None,
                in_ego_path,
                path_reason or "missing_temporal_evidence",
            )
            return self._global_observation

        delta_seconds = timestamp - self._previous_timestamp
        emd_started = time.perf_counter_ns()
        self.last_temporal_alpha = 1.0 - math.exp(
            -delta_seconds / self.config.temporal_time_constant_seconds
        )
        if self.config.use_optical_flow_divergence:
            self._motion = _normal_flow_motion(
                self._previous_frame,
                retina,
                delta_seconds,
                self.config,
            )
            current_on = self._filtered_on
            current_off = self._filtered_off
            self.last_motion_method = "normal_flow_divergence"
        else:
            raw_on, raw_off = _on_off_channels(
                self._previous_frame,
                retina,
                self.config.temporal_threshold,
            )
            current_on = _low_pass(raw_on, self._filtered_on, self.last_temporal_alpha)
            current_off = _low_pass(raw_off, self._filtered_off, self.last_temporal_alpha)
            delayed_on = (
                self._filtered_on
                if self._filtered_on is not None
                else _zeros_like(retina)
            )
            delayed_off = (
                self._filtered_off
                if self._filtered_off is not None
                else _zeros_like(retina)
            )
            self._motion = _correlation_motion(
                delayed_on,
                delayed_off,
                current_on,
                current_off,
                delta_seconds,
                self.config,
            )
            self.last_motion_method = "correlation_emd"
        self._pooled_motion = None
        self.last_stage_timings_ms["emd"] = _elapsed_ms(emd_started)
        self.motion_computation_count += 1
        self._previous_frame = retina
        self._previous_raw_frame = raw_retina
        self._previous_timestamp = timestamp
        self._previous_luminance_median = raw_luminance_median
        self._filtered_on = current_on
        self._filtered_off = current_off
        path_reason = _global_path_reason(in_ego_path)
        if path_reason is not None:
            self._states.pop(("global",), None)
            self._global_observation = self._unknown(
                timestamp, None, in_ego_path, path_reason
            )
            return self._global_observation
        self._global_observation = self._score_bounds(
            self._global_bounds(),
            state_key=("global",),
            track_id=None,
            in_ego_path=in_ego_path,
        )
        return self._global_observation

    process_frame = update

    def score_global(self, *, in_ego_path: bool | None = None) -> LoomingObservation:
        _require_tristate("in_ego_path", in_ego_path)
        self._require_current_frame()
        assert self._timestamp is not None
        path_reason = _global_path_reason(in_ego_path)
        if path_reason is not None:
            self._states.pop(("global",), None)
            self._score_diagnostics.pop(("global",), None)
            return self._unknown(self._timestamp, None, in_ego_path, path_reason)
        if self._motion is None:
            self._score_diagnostics.pop(("global",), None)
            reason = self._global_observation.reason if self._global_observation else "no_current_frame"
            return self._unknown(self._timestamp, None, in_ego_path, reason)
        if self._global_observation and self._global_observation.in_ego_path == in_ego_path:
            return self._global_observation
        return self._score_bounds(
            self._global_bounds(),
            state_key=("global",),
            track_id=None,
            in_ego_path=in_ego_path,
        )

    def score_region(
        self,
        bounds: Bounds,
        *,
        track_id: str,
        in_ego_path: bool | None,
        fresh: bool | None = None,
        association_stable: bool | None = None,
        normalized: bool = False,
    ) -> LoomingObservation:
        """Score one track; all safety metadata is explicit and fail-closed."""
        self._require_current_frame()
        assert self._timestamp is not None
        if not isinstance(track_id, str) or not track_id.strip():
            raise TypeError("track_id must be a non-empty string")
        _require_tristate("in_ego_path", in_ego_path)
        _require_tristate("fresh", fresh)
        _require_tristate("association_stable", association_stable)
        if type(normalized) is not bool:
            raise TypeError("normalized must be boolean")
        state_key = ("track", track_id)

        reason = _track_unknown_reason(in_ego_path, fresh, association_stable)
        if reason is not None:
            self._states.pop(state_key, None)
            self._score_diagnostics.pop(state_key, None)
            return self._unknown(self._timestamp, track_id, in_ego_path, reason)
        converted = self._convert_bounds(bounds, normalized=normalized)
        if converted is None:
            self._states.pop(state_key, None)
            self._score_diagnostics.pop(state_key, None)
            return self._unknown(self._timestamp, track_id, in_ego_path, "invalid_bounds")
        if self._motion is None:
            self._states.pop(state_key, None)
            self._score_diagnostics.pop(state_key, None)
            reason = self._global_observation.reason if self._global_observation else "no_current_frame"
            return self._unknown(self._timestamp, track_id, in_ego_path, reason)

        cache_key = (track_id, converted, in_ego_path, fresh, association_stable)
        if cache_key in self._region_cache:
            return self._region_cache[cache_key]
        observation = self._score_bounds(
            converted,
            state_key=state_key,
            track_id=track_id,
            in_ego_path=in_ego_path,
        )
        self._region_cache[cache_key] = observation
        return observation

    def score_regions(
        self,
        regions: Mapping[str, Bounds],
        *,
        in_ego_path: Mapping[str, bool | None] | None = None,
        fresh: Mapping[str, bool | None] | None = None,
        association_stable: Mapping[str, bool | None] | None = None,
        normalized: bool = False,
    ) -> dict[str, LoomingObservation]:
        if not isinstance(regions, Mapping):
            raise TypeError("regions must be a mapping")
        active_track_ids = set(regions)
        for state_key in list(self._states):
            if (
                isinstance(state_key, tuple)
                and len(state_key) == 2
                and state_key[0] == "track"
                and state_key[1] not in active_track_ids
            ):
                self._states.pop(state_key, None)
                self._score_diagnostics.pop(state_key, None)
        paths = in_ego_path or {}
        freshness = fresh or {}
        associations = association_stable or {}
        return {
            track_id: self.score_region(
                bounds,
                track_id=track_id,
                in_ego_path=paths.get(track_id),
                fresh=freshness.get(track_id),
                association_stable=associations.get(track_id),
                normalized=normalized,
            )
            for track_id, bounds in regions.items()
        }

    def score_diagnostics(
        self, track_id: str | None = None
    ) -> LoomingScoreDiagnostics | None:
        """Return an immutable current-frame diagnostic snapshot."""
        if track_id is not None and (
            not isinstance(track_id, str) or not track_id.strip()
        ):
            raise TypeError("track_id must be a non-empty string or null")
        state_key: object = ("global",) if track_id is None else ("track", track_id)
        return self._score_diagnostics.get(state_key)

    def directional_response(
        self, bounds: Bounds | None = None, *, normalized: bool = False
    ) -> dict[str, float]:
        """Expose cardinal EMD totals and radial population terms for evaluation."""
        self._require_current_frame()
        if self._motion is None:
            raise RuntimeError("current frame has no temporal motion evidence")
        if bounds is None:
            converted = (0, 0, self.config.width, self.config.height)
        else:
            converted = self._convert_bounds(bounds, normalized=normalized)
            if converted is None:
                raise ValueError("bounds are outside the current source frame")
        area = (converted[2] - converted[0]) * (converted[3] - converted[1])
        totals = {
            direction: _sum_bounds(getattr(self._motion, direction), converted, self.config.width) / area
            for direction in _DIRECTIONS
        }
        if self._pooled_motion is None:
            self._pooled_motion = _aggregate_motion(
                self._motion,
                self.lplc2_radius_pixels,
                self.config.width,
                self.config.height,
            )
        radial = _radial_evidence(
            self._pooled_motion, converted, self.config, exclude=None
        )
        totals.update(
            radial_expansion=radial.expansion,
            radial_contraction=radial.contraction,
            population_vote=radial.population_vote,
        )
        return totals

    def _score_bounds(
        self,
        bounds: tuple[int, int, int, int],
        *,
        state_key: object,
        track_id: str | None,
        in_ego_path: bool | None,
    ) -> LoomingObservation:
        assert self._motion is not None and self._timestamp is not None
        state = self._states.get(state_key)
        bounds_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
        if state is not None and track_id is not None:
            if state.last_frame_index == self._frame_index:
                assert state.last_observation is not None
                return state.last_observation
            skipped_frame = (
                state.last_frame_index is not None
                and self._frame_index != state.last_frame_index + 1
            )
            stale_score = (
                state.last_timestamp is not None
                and self._timestamp - state.last_timestamp > self.config.max_frame_gap_seconds
            )
            if skipped_frame or stale_score:
                state = _CueState()
                self._states[state_key] = state
        geometric_recession = (
            self.config.confidence_model == "residual_directional_v2"
            and track_id is not None
            and state is not None
            and state.last_bounds_area is not None
            and bounds_area < state.last_bounds_area
        )
        lplc2_started = time.perf_counter_ns()
        if self._pooled_motion is None:
            self._pooled_motion = _aggregate_motion(
                self._motion,
                self.lplc2_radius_pixels,
                self.config.width,
                self.config.height,
            )
        ego_estimate: _EgoMotionEstimate | None = None
        raw_radial_expansion = 0.0
        compensated_radial_expansion = 0.0
        if self.config.confidence_model == "residual_directional_v2":
            raw_radial_expansion = _radial_expansion_only(
                self._pooled_motion, bounds, self.config
            )
            fit_bounds = (
                self._global_bounds()
                if _inside_ego_corridor(bounds, self.config)
                else bounds
            )
            if fit_bounds not in self._ego_motion_cache:
                self._ego_motion_cache[fit_bounds] = _estimate_ego_motion(
                    self._motion,
                    self._previous_frame,
                    self.config,
                    exclude=fit_bounds,
                )
            ego_estimate = self._ego_motion_cache[fit_bounds]
            if not ego_estimate.valid and self.last_photometric_static:
                ego_estimate = _EgoMotionEstimate(
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    True,
                    None,
                )
            if not ego_estimate.valid:
                raw_interior = _radial_evidence(
                    self._pooled_motion, bounds, self.config, exclude=None
                )
                if self.config.use_local_surround_normalization:
                    surround_bounds = _expand_bounds(bounds, self.config)
                    surround = _radial_evidence(
                        self._pooled_motion,
                        surround_bounds,
                        self.config,
                        exclude=bounds,
                    )
                else:
                    surround = _RadialEvidence(0.0, 0.0, 0.0, 0.0)
                self._states[state_key] = _CueState()
                state = self._states[state_key]
                observation = LoomingObservation(
                    self._timestamp,
                    track_id,
                    0.0,
                    0.0,
                    None,
                    in_ego_path,
                    "unknown_ego_motion",
                )
                self._score_diagnostics[state_key] = LoomingScoreDiagnostics(
                    interior_expansion=raw_interior.expansion,
                    interior_contraction=raw_interior.contraction,
                    surround_expansion=surround.expansion,
                    surround_contraction=surround.contraction,
                    residual_expansion=0.0,
                    normalized_drive=0.0,
                    population_support=raw_interior.population_vote,
                    directional_confidence=0.0,
                    gf_accumulator=0.0,
                    current_positive=False,
                    score_threshold_passed=False,
                    confidence_threshold_passed=False,
                    persistence_threshold_passed=False,
                    ego_translation_x=ego_estimate.translation_x
                    / self._motion.delta_seconds,
                    ego_translation_y=ego_estimate.translation_y
                    / self._motion.delta_seconds,
                    ego_rotation_rate=ego_estimate.rotation
                    / self._motion.delta_seconds,
                    ego_motion_inlier_fraction=ego_estimate.inlier_fraction,
                    ego_motion_valid=False,
                    raw_radial_expansion=raw_radial_expansion,
                    compensated_radial_expansion=0.0,
                    residual_rotation_score=ego_estimate.residual_rotation_score,
                    abstention_reason=(
                        ego_estimate.abstention_reason or "ego_motion_invalid"
                    ),
                )
                state.last_frame_index = self._frame_index
                state.last_timestamp = self._timestamp
                state.last_observation = observation
                self.last_stage_timings_ms["lplc2"] += _elapsed_ms(lplc2_started)
                return observation
            compensated_motion = _compensate_ego_motion(
                self._pooled_motion, ego_estimate, self.config
            )
            interior = _radial_evidence(
                compensated_motion, bounds, self.config, exclude=None
            )
            compensated_radial_expansion = interior.expansion
            if self.config.use_local_surround_normalization:
                surround_bounds = _expand_bounds(bounds, self.config)
                surround = _radial_evidence(
                    compensated_motion,
                    surround_bounds,
                    self.config,
                    exclude=bounds,
                )
            else:
                surround = _RadialEvidence(0.0, 0.0, 0.0, 0.0)
        else:
            interior = _radial_evidence(
                self._pooled_motion, bounds, self.config, exclude=None
            )
            if self.config.use_local_surround_normalization:
                surround_bounds = _expand_bounds(bounds, self.config)
                surround = _radial_evidence(
                    self._pooled_motion, surround_bounds, self.config, exclude=bounds
                )
            else:
                surround = _RadialEvidence(0.0, 0.0, 0.0, 0.0)
        expansion = max(
            0.0,
            interior.expansion - self.config.surround_subtraction_gain * surround.expansion,
        )
        contraction = max(
            0.0,
            interior.contraction - self.config.surround_subtraction_gain * surround.contraction,
        )
        signed = expansion - contraction
        raw_score = max(0.0, signed)
        normalized_drive = _normalized_v2_drive(
            raw_score, self.config.emd_response_threshold
        )
        residual_signal = expansion + contraction
        directional_confidence = (
            0.0
            if residual_signal <= 1e-12
            else max(0.0, min(1.0, signed / residual_signal))
        )
        population_support = (
            interior.population_vote
            if self.config.use_population_voting
            else (1.0 if residual_signal > 1e-12 else 0.0)
        )
        if self.config.confidence_model == "residual_directional_v2":
            instantaneous_score = normalized_drive
            confidence = min(
                1.0,
                normalized_drive * directional_confidence * population_support,
            )
        else:
            instantaneous_score = raw_score
            if self.config.use_population_voting:
                confidence = min(
                    1.0,
                    interior.confidence * max(0.0, 1.0 - surround.population_vote),
                )
            else:
                confidence = interior.confidence
        angular_rate = signed / self._motion.delta_seconds
        self.last_stage_timings_ms["lplc2"] += _elapsed_ms(lplc2_started)

        gf_started = time.perf_counter_ns()
        if state is None:
            state = self._states.setdefault(state_key, _CueState())
        opposing_after_approach = signed < 0.0 and (
            state.accumulator > 0.0 or any(state.history)
        )
        explicit_recession = (
            self.config.confidence_model == "residual_directional_v2"
            and (opposing_after_approach or geometric_recession)
        )
        if explicit_recession:
            state.accumulator = 0.0
            state.confidence_numerator = 0.0
            state.confidence_denominator = 0.0
            state.history.clear()
        elapsed = (
            self._motion.delta_seconds
            if state.last_timestamp is None
            else self._timestamp - state.last_timestamp
        )
        decay_factor = math.exp(
            -self.config.accumulator_decay_per_second * elapsed
        )
        if self.config.use_gf_accumulation:
            state.accumulator = min(
                1.0,
                state.accumulator * decay_factor
                + self.config.accumulator_gain * instantaneous_score,
            )
            if self.config.confidence_model == "residual_directional_v2":
                state.confidence_numerator *= decay_factor
                state.confidence_denominator *= decay_factor
                if normalized_drive > 0.0:
                    state.confidence_numerator += normalized_drive * confidence
                    state.confidence_denominator += normalized_drive
        else:
            state.accumulator = instantaneous_score
            state.confidence_numerator = confidence
            state.confidence_denominator = 1.0 if normalized_drive > 0.0 else 0.0
        state.last_timestamp = self._timestamp
        state.last_bounds_area = bounds_area
        temporal_confidence = confidence
        if (
            self.config.confidence_model == "residual_directional_v2"
            and normalized_drive <= 0.0
            and state.confidence_denominator > 1e-12
        ):
            temporal_confidence = min(
                1.0,
                state.confidence_numerator / state.confidence_denominator,
            )
        persistence_score = (
            state.accumulator
            if self.config.use_gf_accumulation
            else instantaneous_score
        )
        current_positive = signed > 0.0 and (
            normalized_drive > 0.0
            if self.config.confidence_model == "residual_directional_v2"
            else raw_score >= self.config.emd_response_threshold
        )
        cue_positive = current_positive
        if self.config.confidence_model == "residual_directional_v2":
            # The GF output may remain valid during zero-motion raster stalls,
            # but contraction or an already-emitted cue blocks stale reuse.
            holding_after_emission = (
                normalized_drive <= 0.0
                and state.last_observation is not None
                and state.last_observation.reason
                in {"looming_persistent", "looming_refractory"}
            )
            cue_positive = (
                not explicit_recession
                and not holding_after_emission
                and signed >= 0.0
                and state.accumulator > 0.0
            )
        high_confident = (
            cue_positive
            and persistence_score >= self.config.high_score_threshold
            and temporal_confidence >= self.config.minimum_confidence
        )
        state.history.append(high_confident)
        candidate_persistent = (
            len(state.history) == self.config.persistence_window
            and sum(state.history) >= self.config.persistence_required
        )
        candidate_active = candidate_persistent and (
            high_confident
            if self.config.confidence_model == "residual_directional_v2"
            else True
        )
        self._score_diagnostics[state_key] = LoomingScoreDiagnostics(
            interior_expansion=interior.expansion,
            interior_contraction=interior.contraction,
            surround_expansion=surround.expansion,
            surround_contraction=surround.contraction,
            residual_expansion=expansion,
            normalized_drive=normalized_drive,
            population_support=population_support,
            directional_confidence=directional_confidence,
            gf_accumulator=state.accumulator,
            current_positive=current_positive,
            score_threshold_passed=(
                persistence_score >= self.config.high_score_threshold
            ),
            confidence_threshold_passed=(
                temporal_confidence >= self.config.minimum_confidence
            ),
            persistence_threshold_passed=candidate_persistent,
            ego_translation_x=(
                ego_estimate.translation_x / self._motion.delta_seconds
                if ego_estimate is not None
                else 0.0
            ),
            ego_translation_y=(
                ego_estimate.translation_y / self._motion.delta_seconds
                if ego_estimate is not None
                else 0.0
            ),
            ego_rotation_rate=(
                ego_estimate.rotation / self._motion.delta_seconds
                if ego_estimate is not None
                else 0.0
            ),
            ego_motion_inlier_fraction=(
                ego_estimate.inlier_fraction if ego_estimate is not None else 0.0
            ),
            ego_motion_valid=ego_estimate.valid if ego_estimate is not None else False,
            raw_radial_expansion=raw_radial_expansion,
            compensated_radial_expansion=compensated_radial_expansion,
            residual_rotation_score=(
                ego_estimate.residual_rotation_score
                if ego_estimate is not None
                else 0.0
            ),
            abstention_reason=(
                ego_estimate.abstention_reason
                if ego_estimate is not None
                else "disabled_v1"
            ),
        )
        if not cue_positive:
            reason = "decaying" if state.accumulator > 0.0 else "no_looming"
        elif candidate_active and self.config.persistence_required < 3:
            reason = "looming_candidate_unsafe"
        elif candidate_active and self._timestamp >= state.refractory_until:
            reason = "looming_persistent"
            state.refractory_until = self._timestamp + self.config.refractory_seconds
        elif candidate_active:
            reason = "looming_refractory"
        elif any(state.history):
            reason = "collecting_evidence"
        elif state.accumulator > 0.0:
            reason = "decaying"
        else:
            reason = "no_looming"
        self.last_stage_timings_ms["gf"] += _elapsed_ms(gf_started)
        observation = LoomingObservation(
            self._timestamp,
            track_id,
            state.accumulator,
            temporal_confidence,
            angular_rate,
            in_ego_path,
            reason,
        )
        state.last_frame_index = self._frame_index
        state.last_observation = observation
        return observation

    def _convert_bounds(
        self, bounds: Bounds, *, normalized: bool
    ) -> tuple[int, int, int, int] | None:
        if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes)) or len(bounds) != 4:
            return None
        values: list[float] = []
        for value in bounds:
            if isinstance(value, bool) or not isinstance(value, Real):
                return None
            converted = float(value)
            if not math.isfinite(converted):
                return None
            values.append(converted)
        x1, y1, x2, y2 = values
        source_width = 1.0 if normalized else float(self._source_width)
        source_height = 1.0 if normalized else float(self._source_height)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > source_width or y2 > source_height:
            return None
        left = math.floor(x1 / source_width * self.config.width)
        top = math.floor(y1 / source_height * self.config.height)
        right = math.ceil(x2 / source_width * self.config.width)
        bottom = math.ceil(y2 / source_height * self.config.height)
        if right - left < 3 or bottom - top < 3:
            return None
        return left, top, right, bottom

    def _global_bounds(self) -> tuple[int, int, int, int]:
        roi_width = max(3, round(self.config.width * self.config.global_roi_width_fraction))
        left = (self.config.width - roi_width) // 2
        top = math.floor(self.config.height * self.config.global_roi_top_fraction)
        bottom = math.ceil(self.config.height * self.config.global_roi_bottom_fraction)
        return left, top, left + roi_width, bottom

    def _prime(
        self,
        retina: Any,
        timestamp: float,
        raw_luminance_median: float,
        *,
        raw_retina: Any,
    ) -> None:
        self._previous_frame = retina
        self._previous_raw_frame = raw_retina
        self._previous_timestamp = timestamp
        self._previous_luminance_median = raw_luminance_median
        zeros = _zeros_like(retina)
        self._filtered_on = zeros
        self._filtered_off = zeros.copy() if np is not None else zeros
        self._motion = None
        self._pooled_motion = None
        self.last_temporal_alpha = 0.0
        self.last_motion_method = "none"

    def _reset_temporal(self, *, reset_states: bool) -> None:
        self._previous_timestamp = None
        self._previous_luminance_median = None
        self._previous_raw_frame = None
        self._photometric_domain_active = False
        self._previous_frame = None
        self._filtered_on = None
        self._filtered_off = None
        self._motion = None
        self._pooled_motion = None
        self.last_temporal_alpha = 0.0
        self.last_motion_method = "none"
        if reset_states:
            self._states.clear()

    def _invalidate(
        self, timestamp: float, in_ego_path: bool | None, reason: str
    ) -> LoomingObservation:
        self._reset_temporal(reset_states=True)
        self._global_observation = self._unknown(timestamp, None, in_ego_path, reason)
        return self._global_observation

    def _require_current_frame(self) -> None:
        if self._timestamp is None:
            raise RuntimeError("update must be called before scoring")

    @staticmethod
    def _unknown(
        timestamp: float,
        track_id: str | None,
        in_ego_path: bool | None,
        reason: str,
    ) -> LoomingObservation:
        return LoomingObservation(timestamp, track_id, 0.0, 0.0, None, in_ego_path, reason)


def fuse_looming_warning(
    base_warning: str | None,
    observation: LoomingObservation,
) -> LoomingFusionDecision:
    """Fuse only a persistent, in-path cue and never lower the baseline."""
    if base_warning not in {None, "safe", "caution", "warning"}:
        raise ValueError("base_warning must be safe, caution, warning, or null")
    if not isinstance(observation, LoomingObservation):
        raise TypeError("observation must be LoomingObservation")
    base_label = "none" if base_warning is None else base_warning
    baseline_protected = base_warning in {"caution", "warning"}

    if observation.in_ego_path is not True:
        fused = base_warning if baseline_protected else "unknown"
        return LoomingFusionDecision(
            base_label,
            fused,
            False,
            "unknown",
            ("ego_path_not_confirmed", "baseline_preserved" if baseline_protected else "fail_closed"),
        )
    if observation.angular_expansion_rate is None or observation.reason in {
        "invalid_bounds",
        "invalid_camera",
        "invalid_timestamp_delta",
        "missing_temporal_evidence",
        "no_current_frame",
        "outside_ego_path",
        "stale_track",
        "timestamp_gap",
        "unknown_ego_path",
        "unknown_track_association",
        "unknown_track_freshness",
        "unstable_track_association",
    }:
        fused = base_warning if baseline_protected else "unknown"
        return LoomingFusionDecision(
            base_label,
            fused,
            False,
            "unknown",
            (observation.reason, "baseline_preserved" if baseline_protected else "fail_closed"),
        )

    positive_cue = observation.reason == "looming_persistent"
    if base_warning == "warning":
        return LoomingFusionDecision(
            base_label,
            "warning",
            False,
            "agree" if positive_cue else "baseline_higher",
            ("baseline_warning", observation.reason),
        )
    if base_warning == "caution":
        if positive_cue:
            return LoomingFusionDecision(
                base_label,
                "warning",
                True,
                "looming_higher",
                ("baseline_caution", "persistent_high_looming", "escalated"),
            )
        return LoomingFusionDecision(
            base_label,
            "caution",
            False,
            "baseline_higher",
            ("baseline_caution", observation.reason),
        )
    if positive_cue:
        return LoomingFusionDecision(
            base_label,
            "rapid_approach",
            True,
            "looming_higher",
            ("qualitative_rapid_approach", "persistent_high_looming"),
        )
    fused = "safe" if base_warning == "safe" else "unknown"
    return LoomingFusionDecision(
        base_label,
        fused,
        False,
        "agree" if fused == "safe" else "unknown",
        (observation.reason, "baseline_safe" if fused == "safe" else "missing_baseline"),
    )


def _track_unknown_reason(
    in_ego_path: bool | None,
    fresh: bool | None,
    association_stable: bool | None,
) -> str | None:
    if in_ego_path is None:
        return "unknown_ego_path"
    if in_ego_path is False:
        return "outside_ego_path"
    if fresh is None:
        return "unknown_track_freshness"
    if fresh is False:
        return "stale_track"
    if association_stable is None:
        return "unknown_track_association"
    if association_stable is False:
        return "unstable_track_association"
    return None


def _global_path_reason(in_ego_path: bool | None) -> str | None:
    if in_ego_path is None:
        return "unknown_ego_path"
    if in_ego_path is False:
        return "outside_ego_path"
    return None


def _timestamp(value: float) -> float:
    _require_real("timestamp_seconds", value, minimum=0.0)
    return float(value)


def _normalized_v2_drive(residual_expansion: float, response_floor: float) -> float:
    """Map scale-dependent residual EMD energy to a bounded GF input."""
    if residual_expansion <= 0.0:
        return 0.0
    denominator = residual_expansion + max(0.0, response_floor)
    if denominator <= 0.0:
        return 0.0
    return min(1.0, residual_expansion / denominator)


def _require_real(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and converted < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and converted > maximum:
        raise ValueError(f"{name} must be at most {maximum}")


def _require_tristate(name: str, value: bool | None) -> None:
    if value is not None and type(value) is not bool:
        raise TypeError(f"{name} must be boolean or null")


def _to_retina(frame: Frame, config: LoomingConfig) -> tuple[Any, int, int]:
    if np is not None:
        return _to_retina_numpy(frame, config)
    return _to_retina_python(frame, config)


def _frame_median(values: Any) -> float:
    if np is not None and hasattr(values, "shape"):
        return float(np.median(values))
    ordered = sorted(float(value) for value in values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) * 0.5


def _center_global_median(values: Any, median_value: float) -> Any:
    shift = 0.5 - median_value
    if np is not None and hasattr(values, "shape"):
        return np.clip(values + np.float32(shift), 0.0, 1.0).astype(
            np.float32, copy=False
        )
    return tuple(min(1.0, max(0.0, float(value) + shift)) for value in values)


def _mean_absolute_difference(first: Any, second: Any) -> float:
    if np is not None and hasattr(first, "shape") and hasattr(second, "shape"):
        return float(np.mean(np.abs(first - second)))
    pairs = tuple(zip(first, second, strict=True))
    return sum(abs(float(left) - float(right)) for left, right in pairs) / max(
        1, len(pairs)
    )


def _to_retina_numpy(frame: Frame, config: LoomingConfig) -> tuple[Any, int, int]:
    array = np.asarray(frame)
    if array.dtype == np.dtype("O") or array.dtype == np.dtype("bool"):
        raise TypeError("frame must be a rectangular numeric array")
    if array.ndim not in {2, 3}:
        raise ValueError("frame must be grayscale or color")
    source_height, source_width = array.shape[:2]
    if source_height == 0 or source_width == 0:
        raise ValueError("frame must not be empty")
    values = array.astype(np.float32, copy=False)
    if array.ndim == 3:
        if array.shape[2] < 3:
            raise ValueError("color pixels need at least three channels")
        values = (
            values[..., 0] * np.float32(0.299)
            + values[..., 1] * np.float32(0.587)
            + values[..., 2] * np.float32(0.114)
        )
    if not bool(np.isfinite(values).all()):
        raise ValueError("frame pixels must be finite")
    minimum = float(values.min())
    maximum = float(values.max())
    if minimum < 0.0 or maximum > 255.0:
        raise ValueError("frame pixels must be in [0, 255]")
    if maximum > 1.0:
        values = values / np.float32(255.0)
    y_indices = np.minimum(
        source_height - 1,
        np.arange(config.height, dtype=np.intp) * source_height // config.height,
    )
    x_indices = np.minimum(
        source_width - 1,
        np.arange(config.width, dtype=np.intp) * source_width // config.width,
    )
    retina = np.ascontiguousarray(values[np.ix_(y_indices, x_indices)], dtype=np.float32)
    return retina, source_width, source_height


def _to_retina_python(frame: Frame, config: LoomingConfig) -> tuple[tuple[float, ...], int, int]:
    if hasattr(frame, "tolist"):
        frame = frame.tolist()  # type: ignore[assignment,union-attr]
    if isinstance(frame, (str, bytes)):
        raise TypeError("frame must be a two-dimensional numeric sequence")
    rows = list(frame)
    if not rows:
        raise ValueError("frame must not be empty")
    materialized: list[list[object]] = []
    for row in rows:
        if isinstance(row, (str, bytes)):
            raise TypeError("frame rows must be numeric sequences")
        materialized.append(list(row))
    source_height = len(materialized)
    source_width = len(materialized[0])
    if source_width == 0 or any(len(row) != source_width for row in materialized):
        raise ValueError("frame rows must be non-empty and rectangular")

    grayscale: list[list[float]] = []
    maximum = 0.0
    for row in materialized:
        gray_row: list[float] = []
        for pixel in row:
            value = _gray_value(pixel)
            if not math.isfinite(value) or not 0.0 <= value <= 255.0:
                raise ValueError("frame pixels must be finite and in [0, 255]")
            maximum = max(maximum, value)
            gray_row.append(value)
        grayscale.append(gray_row)
    scale = 255.0 if maximum > 1.0 else 1.0
    retina: list[float] = []
    for output_y in range(config.height):
        source_y = min(source_height - 1, output_y * source_height // config.height)
        row = grayscale[source_y]
        for output_x in range(config.width):
            source_x = min(source_width - 1, output_x * source_width // config.width)
            retina.append(row[source_x] / scale)
    return tuple(retina), source_width, source_height


def _gray_value(pixel: object) -> float:
    if isinstance(pixel, bool):
        raise TypeError("pixel must be numeric")
    if isinstance(pixel, Real):
        return float(pixel)
    if hasattr(pixel, "tolist"):
        pixel = pixel.tolist()
    if isinstance(pixel, (str, bytes)):
        raise TypeError("pixel must be numeric")
    channels = list(pixel)  # type: ignore[arg-type]
    if len(channels) < 3:
        raise ValueError("color pixels need at least three channels")
    if any(isinstance(channel, bool) or not isinstance(channel, Real) for channel in channels[:3]):
        raise TypeError("pixel channels must be numeric")
    red, green, blue = (float(channels[index]) for index in range(3))
    return 0.299 * red + 0.587 * green + 0.114 * blue


def _zeros_like(values: Any) -> Any:
    if np is not None:
        return np.zeros_like(values, dtype=np.float32)
    return tuple(0.0 for _ in values)


def _on_off_channels(previous: Any, current: Any, threshold: float) -> tuple[Any, Any]:
    if np is not None:
        difference = current - previous
        on = np.maximum(difference, np.float32(0.0))
        off = np.maximum(-difference, np.float32(0.0))
        if threshold > 0.0:
            on = np.where(on >= threshold, on, np.float32(0.0))
            off = np.where(off >= threshold, off, np.float32(0.0))
        return on.astype(np.float32, copy=False), off.astype(np.float32, copy=False)
    on = tuple(max(current_value - previous_value, 0.0) for previous_value, current_value in zip(previous, current))
    off = tuple(max(previous_value - current_value, 0.0) for previous_value, current_value in zip(previous, current))
    if threshold > 0.0:
        on = tuple(value if value >= threshold else 0.0 for value in on)
        off = tuple(value if value >= threshold else 0.0 for value in off)
    return on, off


def _low_pass(raw: Any, previous: Any | None, alpha: float) -> Any:
    if previous is None:
        return raw
    retain = 1.0 - alpha
    if np is not None:
        return (
            np.float32(alpha) * raw + np.float32(retain) * previous
        ).astype(np.float32, copy=False)
    return tuple(alpha * value + retain * old for value, old in zip(raw, previous))


def _normal_flow_motion(
    previous: Any,
    current: Any,
    delta_seconds: float,
    config: LoomingConfig,
) -> _MotionField:
    if np is not None:
        average = (previous + current) * np.float32(0.5)
        gradient_x = np.zeros_like(average, dtype=np.float32)
        gradient_y = np.zeros_like(average, dtype=np.float32)
        gradient_x[:, 1:-1] = (average[:, 2:] - average[:, :-2]) * np.float32(0.5)
        gradient_y[1:-1, :] = (average[2:, :] - average[:-2, :]) * np.float32(0.5)
        temporal = current - previous
        denominator = gradient_x * gradient_x + gradient_y * gradient_y
        valid = denominator >= max(config.temporal_threshold**2, 1e-8)
        velocity_x = np.zeros_like(average, dtype=np.float32)
        velocity_y = np.zeros_like(average, dtype=np.float32)
        velocity_x[valid] = -temporal[valid] * gradient_x[valid] / denominator[valid]
        velocity_y[valid] = -temporal[valid] * gradient_y[valid] / denominator[valid]
        np.clip(velocity_x, -1.0, 1.0, out=velocity_x)
        np.clip(velocity_y, -1.0, 1.0, out=velocity_y)
        return _MotionField(
            np.maximum(velocity_x, 0.0),
            np.maximum(-velocity_x, 0.0),
            np.maximum(-velocity_y, 0.0),
            np.maximum(velocity_y, 0.0),
            delta_seconds,
        )
    return _normal_flow_motion_python(previous, current, delta_seconds, config)


def _normal_flow_motion_python(
    previous: tuple[float, ...],
    current: tuple[float, ...],
    delta_seconds: float,
    config: LoomingConfig,
) -> _MotionField:
    width, height = config.width, config.height
    right = [0.0] * len(current)
    left = [0.0] * len(current)
    up = [0.0] * len(current)
    down = [0.0] * len(current)
    average = [(before + after) * 0.5 for before, after in zip(previous, current)]
    minimum_energy = max(config.temporal_threshold**2, 1e-8)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            index = y * width + x
            gradient_x = (average[index + 1] - average[index - 1]) * 0.5
            gradient_y = (average[index + width] - average[index - width]) * 0.5
            denominator = gradient_x * gradient_x + gradient_y * gradient_y
            if denominator < minimum_energy:
                continue
            temporal = current[index] - previous[index]
            velocity_x = max(-1.0, min(1.0, -temporal * gradient_x / denominator))
            velocity_y = max(-1.0, min(1.0, -temporal * gradient_y / denominator))
            right[index] = max(velocity_x, 0.0)
            left[index] = max(-velocity_x, 0.0)
            down[index] = max(velocity_y, 0.0)
            up[index] = max(-velocity_y, 0.0)
    return _MotionField(tuple(right), tuple(left), tuple(up), tuple(down), delta_seconds)


def _correlation_motion(
    delayed_on: Any,
    delayed_off: Any,
    current_on: Any,
    current_off: Any,
    delta_seconds: float,
    config: LoomingConfig,
) -> _MotionField:
    if np is not None:
        return _correlation_motion_numpy(
            delayed_on,
            delayed_off,
            current_on,
            current_off,
            delta_seconds,
            config,
        )
    return _correlation_motion_python(
        delayed_on,
        delayed_off,
        current_on,
        current_off,
        delta_seconds,
        config,
    )


def _correlation_motion_numpy(
    delayed_on: Any,
    delayed_off: Any,
    current_on: Any,
    current_off: Any,
    delta_seconds: float,
    config: LoomingConfig,
) -> _MotionField:
    shape = (config.height, config.width)
    right = np.zeros(shape, dtype=np.float32)
    left = np.zeros(shape, dtype=np.float32)
    up = np.zeros(shape, dtype=np.float32)
    down = np.zeros(shape, dtype=np.float32)
    for distance in range(1, config.motion_search_radius + 1):
        weight = np.float32(1.0 / distance)
        horizontal_forward = (
            delayed_on[:, :-distance] * current_on[:, distance:]
            + delayed_off[:, :-distance] * current_off[:, distance:]
        )
        horizontal_reverse = (
            delayed_on[:, distance:] * current_on[:, :-distance]
            + delayed_off[:, distance:] * current_off[:, :-distance]
        )
        horizontal_difference = horizontal_forward - horizontal_reverse
        right[:, distance:] += weight * np.maximum(horizontal_difference, 0.0)
        left[:, :-distance] += weight * np.maximum(-horizontal_difference, 0.0)

        vertical_forward = (
            delayed_on[:-distance, :] * current_on[distance:, :]
            + delayed_off[:-distance, :] * current_off[distance:, :]
        )
        vertical_reverse = (
            delayed_on[distance:, :] * current_on[:-distance, :]
            + delayed_off[distance:, :] * current_off[:-distance, :]
        )
        vertical_difference = vertical_forward - vertical_reverse
        down[distance:, :] += weight * np.maximum(vertical_difference, 0.0)
        up[:-distance, :] += weight * np.maximum(-vertical_difference, 0.0)
    normalizer = np.float32(
        sum(1.0 / distance for distance in range(1, config.motion_search_radius + 1))
    )
    for response in (right, left, up, down):
        np.clip(response / normalizer, 0.0, 1.0, out=response)
    return _MotionField(right, left, up, down, delta_seconds)


def _correlation_motion_python(
    delayed_on: tuple[float, ...],
    delayed_off: tuple[float, ...],
    current_on: tuple[float, ...],
    current_off: tuple[float, ...],
    delta_seconds: float,
    config: LoomingConfig,
) -> _MotionField:
    width, height = config.width, config.height
    size = width * height
    responses = {direction: [0.0] * size for direction in _DIRECTIONS}
    for y in range(height):
        for x in range(width):
            index = y * width + x
            for distance in range(1, config.motion_search_radius + 1):
                weight = 1.0 / distance
                if x >= distance:
                    neighbor = index - distance
                    forward = _emd_pair(delayed_on, delayed_off, current_on, current_off, neighbor, index)
                    reverse = _emd_pair(delayed_on, delayed_off, current_on, current_off, index, neighbor)
                    responses["right"][index] += weight * max(0.0, forward - reverse)
                    responses["left"][neighbor] += weight * max(0.0, reverse - forward)
                if y >= distance:
                    neighbor = index - distance * width
                    forward = _emd_pair(delayed_on, delayed_off, current_on, current_off, neighbor, index)
                    reverse = _emd_pair(delayed_on, delayed_off, current_on, current_off, index, neighbor)
                    responses["down"][index] += weight * max(0.0, forward - reverse)
                    responses["up"][neighbor] += weight * max(0.0, reverse - forward)
    normalizer = sum(1.0 / distance for distance in range(1, config.motion_search_radius + 1))
    return _MotionField(
        *(tuple(min(1.0, value / normalizer) for value in responses[direction]) for direction in _DIRECTIONS),
        delta_seconds,
    )


def _emd_pair(
    delayed_on: tuple[float, ...],
    delayed_off: tuple[float, ...],
    current_on: tuple[float, ...],
    current_off: tuple[float, ...],
    source: int,
    target: int,
) -> float:
    return delayed_on[source] * current_on[target] + delayed_off[source] * current_off[target]


def _radial_evidence(
    motion: _MotionField,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _RadialEvidence:
    if np is not None:
        return _radial_evidence_numpy(motion, bounds, config, exclude=exclude)
    return _radial_evidence_python(motion, bounds, config, exclude=exclude)


def _radial_expansion_only(
    motion: _MotionField,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
) -> float:
    """Cheap raw diagnostic that computes expansion only, not the full LPLC2 vote."""
    if config.use_optical_flow_divergence:
        return _radial_evidence(motion, bounds, config, exclude=None).expansion
    if np is not None and hasattr(motion.right, "shape"):
        left, top, right, bottom = bounds
        center_x = (left + right - 1) / 2.0
        center_y = (top + bottom - 1) / 2.0
        x_first = np.arange(left, math.floor(center_x) + 1, dtype=np.intp)
        x_second = np.rint(2.0 * center_x - x_first).astype(np.intp)
        x_valid = x_second < right
        x_first, x_second = x_first[x_valid], x_second[x_valid]
        y_all = np.arange(top, bottom, dtype=np.intp)
        y_first = np.arange(top, math.floor(center_y) + 1, dtype=np.intp)
        y_second = np.rint(2.0 * center_y - y_first).astype(np.intp)
        y_valid = y_second < bottom
        y_first, y_second = y_first[y_valid], y_second[y_valid]
        x_all = np.arange(left, right, dtype=np.intp)
        horizontal_left = motion.left[np.ix_(y_all, x_first)]
        horizontal_right = motion.right[np.ix_(y_all, x_second)]
        vertical_up = motion.up[np.ix_(y_first, x_all)]
        vertical_down = motion.down[np.ix_(y_second, x_all)]
        if config.use_multiplicative_integration:
            expansion = np.concatenate(
                (
                    np.sqrt(horizontal_left * horizontal_right).ravel(),
                    np.sqrt(vertical_up * vertical_down).ravel(),
                )
            )
        else:
            expansion = np.concatenate(
                (
                    ((horizontal_left + horizontal_right) * 0.5).ravel(),
                    ((vertical_up + vertical_down) * 0.5).ravel(),
                )
            )
        active = expansion[expansion >= config.emd_response_threshold]
        if active.size == 0:
            return 0.0
        perimeter = max(1.0, 2.0 * ((right - left) + (bottom - top)))
        vote = min(1.0, active.size / perimeter)
        strength = float(active.mean())
        return min(1.0, strength * math.sqrt(vote)) if config.use_population_voting else min(1.0, strength)

    left, top, right, bottom = bounds
    center_x, center_y = (left + right - 1) / 2.0, (top + bottom - 1) / 2.0
    values: list[float] = []
    for x in range(left, math.floor(center_x) + 1):
        mirror_x = round(2.0 * center_x - x)
        if mirror_x >= right:
            continue
        for y in range(top, bottom):
            first, second = y * config.width + x, y * config.width + mirror_x
            value = (
                math.sqrt(motion.left[first] * motion.right[second])
                if config.use_multiplicative_integration
                else (motion.left[first] + motion.right[second]) * 0.5
            )
            if value >= config.emd_response_threshold:
                values.append(value)
    for y in range(top, math.floor(center_y) + 1):
        mirror_y = round(2.0 * center_y - y)
        if mirror_y >= bottom:
            continue
        for x in range(left, right):
            first, second = y * config.width + x, mirror_y * config.width + x
            value = (
                math.sqrt(motion.up[first] * motion.down[second])
                if config.use_multiplicative_integration
                else (motion.up[first] + motion.down[second]) * 0.5
            )
            if value >= config.emd_response_threshold:
                values.append(value)
    if not values:
        return 0.0
    perimeter = max(1.0, 2.0 * ((right - left) + (bottom - top)))
    vote = min(1.0, len(values) / perimeter)
    strength = sum(values) / len(values)
    return min(1.0, strength * math.sqrt(vote)) if config.use_population_voting else min(1.0, strength)


def _inside_ego_corridor(
    bounds: tuple[int, int, int, int], config: LoomingConfig
) -> bool:
    center_x = (config.width - 1) * 0.5
    half_width = config.width * config.global_roi_width_fraction * 0.5
    return (
        bounds[0] >= center_x - half_width
        and bounds[2] <= center_x + half_width
        and bounds[1] >= config.height * config.global_roi_top_fraction
        and bounds[3] <= config.height * config.global_roi_bottom_fraction
    )


def _estimate_ego_motion(
    motion: _MotionField,
    frame: Any,
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _EgoMotionEstimate:
    """Fit only image-plane translation and rotation from peripheral EMD vectors."""
    if frame is None:
        return _invalid_ego_motion("missing_background_frame")
    if np is not None and hasattr(motion.right, "shape") and hasattr(frame, "shape"):
        return _estimate_ego_motion_numpy(motion, frame, config, exclude=exclude)
    return _estimate_ego_motion_python(motion, frame, config, exclude=exclude)


def _estimate_ego_motion_numpy(
    motion: _MotionField,
    frame: Any,
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _EgoMotionEstimate:
    stride = 3
    height, width = config.height, config.width
    sample_y, sample_x = np.mgrid[1 : height - 1 : stride, 1 : width - 1 : stride]
    keep = np.ones(sample_x.shape, dtype=bool)
    center_x, center_y = (width - 1) * 0.5, (height - 1) * 0.5
    corridor_half_width = width * config.global_roi_width_fraction * 0.5
    corridor_left = center_x - corridor_half_width
    corridor_right = center_x + corridor_half_width
    corridor_top = height * config.global_roi_top_fraction
    corridor_bottom = height * config.global_roi_bottom_fraction
    keep &= ~(
        (sample_x >= corridor_left)
        & (sample_x < corridor_right)
        & (sample_y >= corridor_top)
        & (sample_y < corridor_bottom)
    )
    if exclude is not None:
        margin = max(2, config.motion_search_radius)
        left, top, right, bottom = exclude
        keep &= ~(
            (sample_x >= max(0, left - margin))
            & (sample_x < min(width, right + margin))
            & (sample_y >= max(0, top - margin))
            & (sample_y < min(height, bottom + margin))
        )
    xs = sample_x[keep].astype(np.intp, copy=False)
    ys = sample_y[keep].astype(np.intp, copy=False)
    if xs.size == 0:
        return _invalid_ego_motion("insufficient_background_samples")

    right_map = np.asarray(motion.right, dtype=np.float64)
    left_map = np.asarray(motion.left, dtype=np.float64)
    up_map = np.asarray(motion.up, dtype=np.float64)
    down_map = np.asarray(motion.down, dtype=np.float64)
    horizontal = right_map[ys, xs] - left_map[ys, xs]
    vertical = down_map[ys, xs] - up_map[ys, xs]
    magnitude = np.hypot(horizontal, vertical)
    active = magnitude >= max(1e-5, config.emd_response_threshold * 0.1)
    gray = np.asarray(frame, dtype=np.float64)
    texture = np.maximum.reduce(
        (
            np.abs(gray[ys, xs] - gray[ys, xs - 1]),
            np.abs(gray[ys, xs] - gray[ys, xs + 1]),
            np.abs(gray[ys, xs] - gray[ys - 1, xs]),
            np.abs(gray[ys, xs] - gray[ys + 1, xs]),
        )
    )
    textured = texture >= max(1e-4, config.temporal_threshold)
    active_count = int(np.count_nonzero(active))
    textured_count = int(np.count_nonzero(textured))
    if active_count >= 32 and active_count >= 0.08 * max(1, textured_count):
        selected = active
    elif textured_count >= 32:
        selected = textured
    else:
        return _invalid_ego_motion(
            "textureless_background"
            if textured_count == 0
            else "insufficient_background_samples"
        )

    scale = max(width, height) * 0.5
    x_norm = (xs[selected].astype(np.float64) - center_x) / scale
    y_norm = (ys[selected].astype(np.float64) - center_y) / scale
    return _fit_ego_samples_numpy(
        x_norm,
        y_norm,
        horizontal[selected],
        vertical[selected],
        config,
        scale=scale,
    )


def _fit_ego_samples_numpy(
    x_norm: Any,
    y_norm: Any,
    horizontal: Any,
    vertical: Any,
    config: LoomingConfig,
    *,
    scale: float,
) -> _EgoMotionEstimate:
    count = int(x_norm.size)
    if count < 32:
        return _invalid_ego_motion("insufficient_background_samples")
    design = np.zeros((2 * count, 3), dtype=np.float64)
    design[:count, 0] = 1.0
    design[:count, 2] = -y_norm
    design[count:, 1] = 1.0
    design[count:, 2] = x_norm
    observations = np.concatenate((horizontal, vertical)).astype(np.float64, copy=False)

    parameters = _solve_ego_numpy(
        design, observations, np.arange(count, dtype=np.intp), count
    )
    if parameters is None:
        return _invalid_ego_motion("ill_conditioned_background_fit")
    retained_count = max(32, min(count, int(math.ceil(count * 0.70))))
    for _ in range(4):
        residual = _ego_residual_numpy(design, observations, parameters, count)
        if retained_count < count:
            retained = np.argpartition(residual, retained_count - 1)[:retained_count]
        else:
            retained = np.arange(count, dtype=np.intp)
        parameters = _solve_ego_numpy(design, observations, retained, count)
        if parameters is None:
            return _invalid_ego_motion("ill_conditioned_background_fit")

    residual = _ego_residual_numpy(design, observations, parameters, count)
    median_residual = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_residual)))
    inlier_threshold = max(
        1e-3,
        config.emd_response_threshold * 4.0,
        median_residual + 3.5 * 1.4826 * mad,
    )
    inliers = np.flatnonzero(residual <= inlier_threshold)
    inlier_fraction = float(inliers.size / count)
    if inliers.size < 32 or inlier_fraction < 0.45:
        return _invalid_ego_motion("insufficient_background_inliers", inlier_fraction)
    parameters = _solve_ego_numpy(design, observations, inliers, count)
    if parameters is None:
        return _invalid_ego_motion("ill_conditioned_background_fit", inlier_fraction)
    residual = _ego_residual_numpy(design, observations, parameters, count)
    inliers = np.flatnonzero(residual <= inlier_threshold)
    inlier_fraction = float(inliers.size / count)
    if inliers.size < 32 or inlier_fraction < 0.45:
        return _invalid_ego_motion("insufficient_background_inliers", inlier_fraction)
    inlier_rows = np.concatenate((inliers, inliers + count))
    gram = design[inlier_rows].T @ design[inlier_rows]
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] <= max(1e-12, float(eigenvalues[-1]) * 1e-8):
        return _invalid_ego_motion("ill_conditioned_background_fit", inlier_fraction)
    observed_magnitude = np.hypot(horizontal[inliers], vertical[inliers])
    residual_rotation_score = min(
        1.0,
        float(np.median(residual[inliers]))
        / max(float(np.median(observed_magnitude)), inlier_threshold),
    )
    translation_x, translation_y, normalized_rotation = map(float, parameters)
    return _EgoMotionEstimate(
        translation_x,
        translation_y,
        normalized_rotation / scale,
        inlier_fraction,
        residual_rotation_score,
        True,
        None,
    )


def _ego_residual_numpy(
    design: Any, observations: Any, parameters: Any, count: int
) -> Any:
    predicted = design @ parameters
    return np.hypot(
        observations[:count] - predicted[:count],
        observations[count:] - predicted[count:],
    )


def _solve_ego_numpy(
    design: Any, observations: Any, sample_indices: Any, count: int
) -> Any | None:
    rows = np.concatenate((sample_indices, sample_indices + count))
    matrix = design[rows]
    values = observations[rows]
    gram = matrix.T @ matrix
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] <= max(1e-12, float(eigenvalues[-1]) * 1e-8):
        return None
    try:
        return np.linalg.solve(gram, matrix.T @ values)
    except np.linalg.LinAlgError:
        return None


def _estimate_ego_motion_python(
    motion: _MotionField,
    frame: Any,
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _EgoMotionEstimate:
    width, height = config.width, config.height
    center_x, center_y = (width - 1) * 0.5, (height - 1) * 0.5
    scale = max(width, height) * 0.5
    stride = 3
    corridor_half_width = width * config.global_roi_width_fraction * 0.5
    corridor_left = center_x - corridor_half_width
    corridor_right = center_x + corridor_half_width
    corridor_top = height * config.global_roi_top_fraction
    corridor_bottom = height * config.global_roi_bottom_fraction
    if exclude is not None:
        margin = max(2, config.motion_search_radius)
        left, top, right, bottom = exclude
        exclude = (
            max(0, left - margin),
            max(0, top - margin),
            min(width, right + margin),
            min(height, bottom + margin),
        )

    active_samples: list[tuple[float, float, float, float]] = []
    textured_samples: list[tuple[float, float, float, float]] = []
    active_threshold = max(1e-5, config.emd_response_threshold * 0.1)
    texture_threshold = max(1e-4, config.temporal_threshold)
    for y in range(1, height - 1, stride):
        for x in range(1, width - 1, stride):
            if (
                corridor_left <= x < corridor_right
                and corridor_top <= y < corridor_bottom
            ):
                continue
            if exclude is not None:
                left, top, right, bottom = exclude
                if left <= x < right and top <= y < bottom:
                    continue
            index = y * width + x
            horizontal = motion.right[index] - motion.left[index]
            vertical = motion.down[index] - motion.up[index]
            sample = (
                (x - center_x) / scale,
                (y - center_y) / scale,
                horizontal,
                vertical,
            )
            magnitude = math.hypot(horizontal, vertical)
            if magnitude >= active_threshold:
                active_samples.append(sample)
            pixel = frame[index]
            texture = max(
                abs(pixel - frame[index - 1]),
                abs(pixel - frame[index + 1]),
                abs(pixel - frame[index - width]),
                abs(pixel - frame[index + width]),
            )
            if texture >= texture_threshold:
                textured_samples.append(sample)
    if len(active_samples) >= 32 and len(active_samples) >= 0.08 * max(
        1, len(textured_samples)
    ):
        samples = active_samples
    elif len(textured_samples) >= 32:
        samples = textured_samples
    else:
        return _invalid_ego_motion(
            "textureless_background"
            if not textured_samples
            else "insufficient_background_samples"
        )
    return _fit_ego_samples_python(samples, config, scale=scale)


def _fit_ego_samples_python(
    samples: list[tuple[float, float, float, float]],
    config: LoomingConfig,
    *,
    scale: float,
) -> _EgoMotionEstimate:
    if len(samples) < 32:
        return _invalid_ego_motion("insufficient_background_samples")
    parameters = _solve_ego_python(samples, list(range(len(samples))))
    if parameters is None:
        return _invalid_ego_motion("ill_conditioned_background_fit")
    retained_count = max(32, min(len(samples), int(math.ceil(len(samples) * 0.70))))
    for _ in range(4):
        residuals = _ego_residual_python(samples, parameters)
        best = sorted(range(len(samples)), key=residuals.__getitem__)[:retained_count]
        parameters = _solve_ego_python(samples, best)
        if parameters is None:
            return _invalid_ego_motion("ill_conditioned_background_fit")
    residuals = _ego_residual_python(samples, parameters)
    median_residual = sorted(residuals)[len(residuals) // 2]
    deviations = sorted(abs(value - median_residual) for value in residuals)
    mad = deviations[len(deviations) // 2]
    threshold = max(
        1e-3,
        config.emd_response_threshold * 4.0,
        median_residual + 3.5 * 1.4826 * mad,
    )
    inliers = [index for index, residual in enumerate(residuals) if residual <= threshold]
    fraction = len(inliers) / len(samples)
    if len(inliers) < 32 or fraction < 0.45:
        return _invalid_ego_motion("insufficient_background_inliers", fraction)
    parameters = _solve_ego_python(samples, inliers)
    if parameters is None:
        return _invalid_ego_motion("ill_conditioned_background_fit", fraction)
    residuals = _ego_residual_python(samples, parameters)
    inliers = [index for index, residual in enumerate(residuals) if residual <= threshold]
    fraction = len(inliers) / len(samples)
    if len(inliers) < 32 or fraction < 0.45:
        return _invalid_ego_motion("insufficient_background_inliers", fraction)
    residual_values = sorted(residuals[index] for index in inliers)
    motion_values = sorted(
        math.hypot(samples[index][2], samples[index][3]) for index in inliers
    )
    residual_score = min(
        1.0,
        residual_values[len(residual_values) // 2]
        / max(motion_values[len(motion_values) // 2], threshold),
    )
    return _EgoMotionEstimate(
        parameters[0],
        parameters[1],
        parameters[2] / scale,
        fraction,
        residual_score,
        True,
        None,
    )


def _ego_residual_python(
    samples: list[tuple[float, float, float, float]],
    parameters: tuple[float, float, float],
) -> list[float]:
    translation_x, translation_y, rotation = parameters
    return [
        math.hypot(
            sample[2] - (translation_x - rotation * sample[1]),
            sample[3] - (translation_y + rotation * sample[0]),
        )
        for sample in samples
    ]


def _solve_ego_python(
    samples: list[tuple[float, float, float, float]], indices: list[int]
) -> tuple[float, float, float] | None:
    matrix = [[0.0] * 3 for _ in range(3)]
    values = [0.0] * 3
    for index in indices:
        x, y, horizontal, vertical = samples[index]
        matrix[0][0] += 1.0
        matrix[0][2] -= y
        matrix[2][0] -= y
        matrix[2][2] += y * y
        values[0] += horizontal
        values[2] -= y * horizontal
        matrix[1][1] += 1.0
        matrix[1][2] += x
        matrix[2][1] += x
        matrix[2][2] += x * x
        values[1] += vertical
        values[2] += x * vertical
    augmented = [matrix[row][:] + [values[row]] for row in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-8:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(3):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                augmented[row][item] - factor * augmented[column][item]
                for item in range(4)
            ]
    result = tuple(augmented[row][3] for row in range(3))
    return result if all(math.isfinite(value) for value in result) else None


def _compensate_ego_motion(
    motion: _MotionField,
    estimate: _EgoMotionEstimate,
    config: LoomingConfig,
) -> _MotionField:
    """Subtract fitted translation/rotation only; radial flow stays in the residual."""
    if np is not None and hasattr(motion.right, "shape"):
        rows = np.arange(config.height, dtype=np.float32)[:, None]
        columns = np.arange(config.width, dtype=np.float32)[None, :]
        center_x, center_y = (config.width - 1) * 0.5, (config.height - 1) * 0.5
        predicted_x = estimate.translation_x - estimate.rotation * (rows - center_y)
        predicted_y = estimate.translation_y + estimate.rotation * (columns - center_x)
        horizontal = motion.right - motion.left
        vertical = motion.down - motion.up
        active = (
            motion.right + motion.left + motion.up + motion.down
        ) >= max(1e-5, config.emd_response_threshold * 0.1)
        horizontal = np.where(active, horizontal - predicted_x, 0.0)
        vertical = np.where(active, vertical - predicted_y, 0.0)
        return _MotionField(
            np.maximum(horizontal, 0.0),
            np.maximum(-horizontal, 0.0),
            np.maximum(-vertical, 0.0),
            np.maximum(vertical, 0.0),
            motion.delta_seconds,
        )
    right: list[float] = []
    left: list[float] = []
    up: list[float] = []
    down: list[float] = []
    center_x, center_y = (config.width - 1) * 0.5, (config.height - 1) * 0.5
    threshold = max(1e-5, config.emd_response_threshold * 0.1)
    for index in range(config.width * config.height):
        x, y = index % config.width, index // config.width
        horizontal = motion.right[index] - motion.left[index]
        vertical = motion.down[index] - motion.up[index]
        if (
            motion.right[index]
            + motion.left[index]
            + motion.up[index]
            + motion.down[index]
            >= threshold
        ):
            horizontal -= estimate.translation_x - estimate.rotation * (y - center_y)
            vertical -= estimate.translation_y + estimate.rotation * (x - center_x)
        else:
            horizontal = vertical = 0.0
        right.append(max(horizontal, 0.0))
        left.append(max(-horizontal, 0.0))
        down.append(max(vertical, 0.0))
        up.append(max(-vertical, 0.0))
    return _MotionField(
        tuple(right), tuple(left), tuple(up), tuple(down), motion.delta_seconds
    )


def _invalid_ego_motion(
    reason: str, inlier_fraction: float = 0.0
) -> _EgoMotionEstimate:
    return _EgoMotionEstimate(0.0, 0.0, 0.0, inlier_fraction, 0.0, False, reason)


def _radial_evidence_numpy(
    motion: _MotionField,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _RadialEvidence:
    left, top, right, bottom = bounds
    right_map = motion.right
    left_map = motion.left
    up_map = motion.up
    down_map = motion.down

    if config.use_optical_flow_divergence:
        return _divergence_evidence_numpy(
            right_map,
            left_map,
            up_map,
            down_map,
            bounds,
            config,
            exclude=exclude,
        )

    center_x = (left + right - 1) / 2.0
    center_y = (top + bottom - 1) / 2.0
    x_first = np.arange(left, math.floor(center_x) + 1, dtype=np.intp)
    x_second = np.rint(2.0 * center_x - x_first).astype(np.intp)
    x_valid = x_second < right
    x_first, x_second = x_first[x_valid], x_second[x_valid]
    y_all = np.arange(top, bottom, dtype=np.intp)

    y_first = np.arange(top, math.floor(center_y) + 1, dtype=np.intp)
    y_second = np.rint(2.0 * center_y - y_first).astype(np.intp)
    y_valid = y_second < bottom
    y_first, y_second = y_first[y_valid], y_second[y_valid]
    x_all = np.arange(left, right, dtype=np.intp)

    horizontal_left = left_map[np.ix_(y_all, x_first)]
    horizontal_right = right_map[np.ix_(y_all, x_second)]
    horizontal_in_left = right_map[np.ix_(y_all, x_first)]
    horizontal_in_right = left_map[np.ix_(y_all, x_second)]
    vertical_up = up_map[np.ix_(y_first, x_all)]
    vertical_down = down_map[np.ix_(y_second, x_all)]
    vertical_in_up = down_map[np.ix_(y_first, x_all)]
    vertical_in_down = up_map[np.ix_(y_second, x_all)]

    if config.use_multiplicative_integration:
        expansion = np.concatenate(
            (
                np.sqrt(horizontal_left * horizontal_right).ravel(),
                np.sqrt(vertical_up * vertical_down).ravel(),
            )
        )
        contraction = np.concatenate(
            (
                np.sqrt(horizontal_in_left * horizontal_in_right).ravel(),
                np.sqrt(vertical_in_up * vertical_in_down).ravel(),
            )
        )
    else:
        expansion = np.concatenate(
            (
                ((horizontal_left + horizontal_right) * 0.5).ravel(),
                ((vertical_up + vertical_down) * 0.5).ravel(),
            )
        )
        contraction = np.concatenate(
            (
                ((horizontal_in_left + horizontal_in_right) * 0.5).ravel(),
                ((vertical_in_up + vertical_in_down) * 0.5).ravel(),
            )
        )
    if exclude is not None:
        horizontal_keep = _horizontal_pair_mask(y_all, x_first, x_second, exclude).ravel()
        vertical_keep = _vertical_pair_mask(x_all, y_first, y_second, exclude).ravel()
        keep = np.concatenate((horizontal_keep, vertical_keep))
        expansion = expansion[keep]
        contraction = contraction[keep]
    return _population_evidence_numpy(expansion, contraction, bounds, config)


def _aggregate_motion(
    motion: _MotionField, radius: int, width: int, height: int
) -> _MotionField:
    if np is None:
        return _MotionField(
            _box_mean_python(motion.right, radius, width, height),
            _box_mean_python(motion.left, radius, width, height),
            _box_mean_python(motion.up, radius, width, height),
            _box_mean_python(motion.down, radius, width, height),
            motion.delta_seconds,
        )
    return _MotionField(
        _box_mean_numpy(motion.right, radius),
        _box_mean_numpy(motion.left, radius),
        _box_mean_numpy(motion.up, radius),
        _box_mean_numpy(motion.down, radius),
        motion.delta_seconds,
    )


def _box_mean_numpy(values: Any, radius: int) -> Any:
    if radius <= 0:
        return values
    height, width = values.shape
    integral = np.pad(values, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    y = np.arange(height)
    x = np.arange(width)
    top = np.maximum(0, y - radius)
    bottom = np.minimum(height, y + radius + 1)
    left = np.maximum(0, x - radius)
    right = np.minimum(width, x + radius + 1)
    totals = (
        integral[bottom[:, None], right[None, :]]
        - integral[top[:, None], right[None, :]]
        - integral[bottom[:, None], left[None, :]]
        + integral[top[:, None], left[None, :]]
    )
    counts = (bottom - top)[:, None] * (right - left)[None, :]
    pooled = totals / np.sqrt(counts)
    return np.clip(pooled, 0.0, 1.0).astype(np.float32, copy=False)


def _box_mean_python(
    values: tuple[float, ...], radius: int, width: int, height: int
) -> tuple[float, ...]:
    # The scalar fallback mirrors the NumPy sum/sqrt(area) aggregation.
    stride = width + 1
    integral = [0.0] * ((height + 1) * stride)
    for y in range(height):
        row_sum = 0.0
        for x in range(width):
            row_sum += values[y * width + x]
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_sum
    pooled: list[float] = []
    for y in range(height):
        top, bottom = max(0, y - radius), min(height, y + radius + 1)
        for x in range(width):
            left, right = max(0, x - radius), min(width, x + radius + 1)
            total = (
                integral[bottom * stride + right]
                - integral[top * stride + right]
                - integral[bottom * stride + left]
                + integral[top * stride + left]
            )
            pooled.append(min(1.0, max(0.0, total / math.sqrt((bottom - top) * (right - left)))))
    return tuple(pooled)


def _horizontal_pair_mask(
    y_values: Any,
    x_first: Any,
    x_second: Any,
    exclude: tuple[int, int, int, int],
) -> Any:
    left, top, right, bottom = exclude
    y_inside = (y_values[:, None] >= top) & (y_values[:, None] < bottom)
    first_inside = y_inside & (x_first[None, :] >= left) & (x_first[None, :] < right)
    second_inside = y_inside & (x_second[None, :] >= left) & (x_second[None, :] < right)
    return ~(first_inside | second_inside)


def _vertical_pair_mask(
    x_values: Any,
    y_first: Any,
    y_second: Any,
    exclude: tuple[int, int, int, int],
) -> Any:
    left, top, right, bottom = exclude
    x_inside = (x_values[None, :] >= left) & (x_values[None, :] < right)
    first_inside = x_inside & (y_first[:, None] >= top) & (y_first[:, None] < bottom)
    second_inside = x_inside & (y_second[:, None] >= top) & (y_second[:, None] < bottom)
    return ~(first_inside | second_inside)


def _population_evidence_numpy(
    expansion_values: Any,
    contraction_values: Any,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
) -> _RadialEvidence:
    if expansion_values.size == 0:
        return _RadialEvidence(0.0, 0.0, 0.0, 0.0)
    active_expansion = expansion_values[expansion_values >= config.emd_response_threshold]
    active_contraction = contraction_values[contraction_values >= config.emd_response_threshold]
    left, top, right, bottom = bounds
    perimeter = max(1.0, 2.0 * ((right - left) + (bottom - top)))
    expansion_vote = min(1.0, active_expansion.size / perimeter)
    contraction_vote = min(1.0, active_contraction.size / perimeter)
    expansion_strength = float(active_expansion.mean()) if active_expansion.size else 0.0
    contraction_strength = float(active_contraction.mean()) if active_contraction.size else 0.0
    if config.use_population_voting:
        expansion = min(1.0, expansion_strength * math.sqrt(expansion_vote))
        contraction = min(1.0, contraction_strength * math.sqrt(contraction_vote))
        support = max(expansion_vote, contraction_vote)
        confidence = min(1.0, support * (0.5 + 0.5 * abs(expansion - contraction)))
    else:
        expansion = min(1.0, expansion_strength)
        contraction = min(1.0, contraction_strength)
        signal = expansion + contraction
        confidence = 0.0 if signal <= 1e-12 else abs(expansion - contraction) / signal
    return _RadialEvidence(expansion, contraction, expansion_vote, confidence)


def _divergence_evidence_numpy(
    right_map: Any,
    left_map: Any,
    up_map: Any,
    down_map: Any,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _RadialEvidence:
    left, top, right, bottom = bounds
    yy, xx = np.mgrid[top:bottom, left:right]
    center_x = (left + right - 1) / 2.0
    center_y = (top + bottom - 1) / 2.0
    dx = xx - center_x
    dy = yy - center_y
    scale = np.maximum(np.abs(dx) + np.abs(dy), 1.0)
    outward = (
        np.where(dx >= 0, right_map[top:bottom, left:right], left_map[top:bottom, left:right])
        * np.abs(dx)
        + np.where(dy >= 0, down_map[top:bottom, left:right], up_map[top:bottom, left:right])
        * np.abs(dy)
    ) / scale
    inward = (
        np.where(dx >= 0, left_map[top:bottom, left:right], right_map[top:bottom, left:right])
        * np.abs(dx)
        + np.where(dy >= 0, up_map[top:bottom, left:right], down_map[top:bottom, left:right])
        * np.abs(dy)
    ) / scale
    if exclude is not None:
        ex_left, ex_top, ex_right, ex_bottom = exclude
        keep = ~(
            (xx >= ex_left) & (xx < ex_right) & (yy >= ex_top) & (yy < ex_bottom)
        )
        outward = outward[keep]
        inward = inward[keep]
    return _population_evidence_numpy(outward.ravel(), inward.ravel(), bounds, config)


def _radial_evidence_python(
    motion: _MotionField,
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
    *,
    exclude: tuple[int, int, int, int] | None,
) -> _RadialEvidence:
    left, top, right, bottom = bounds
    center_x = (left + right - 1) / 2.0
    center_y = (top + bottom - 1) / 2.0
    if config.use_optical_flow_divergence:
        outward_values: list[float] = []
        inward_values: list[float] = []
        for y in range(top, bottom):
            for x in range(left, right):
                if exclude is not None and _excluded_pair(x, y, x, y, exclude):
                    continue
                dx, dy = x - center_x, y - center_y
                scale = max(1.0, abs(dx) + abs(dy))
                index = y * config.width + x
                outward_values.append(
                    (
                        abs(dx) * (motion.right[index] if dx >= 0 else motion.left[index])
                        + abs(dy) * (motion.down[index] if dy >= 0 else motion.up[index])
                    )
                    / scale
                )
                inward_values.append(
                    (
                        abs(dx) * (motion.left[index] if dx >= 0 else motion.right[index])
                        + abs(dy) * (motion.up[index] if dy >= 0 else motion.down[index])
                    )
                    / scale
                )
        return _population_evidence_python(outward_values, inward_values, bounds, config)
    expansion_values: list[float] = []
    contraction_values: list[float] = []

    for x in range(left, math.floor(center_x) + 1):
        mirror_x = round(2.0 * center_x - x)
        if mirror_x >= right:
            continue
        for y in range(top, bottom):
            if _excluded_pair(x, y, mirror_x, y, exclude):
                continue
            first, second = y * config.width + x, y * config.width + mirror_x
            if config.use_multiplicative_integration:
                expansion_values.append(math.sqrt(motion.left[first] * motion.right[second]))
                contraction_values.append(math.sqrt(motion.right[first] * motion.left[second]))
            else:
                expansion_values.append((motion.left[first] + motion.right[second]) * 0.5)
                contraction_values.append((motion.right[first] + motion.left[second]) * 0.5)

    for y in range(top, math.floor(center_y) + 1):
        mirror_y = round(2.0 * center_y - y)
        if mirror_y >= bottom:
            continue
        for x in range(left, right):
            if _excluded_pair(x, y, x, mirror_y, exclude):
                continue
            first, second = y * config.width + x, mirror_y * config.width + x
            if config.use_multiplicative_integration:
                expansion_values.append(math.sqrt(motion.up[first] * motion.down[second]))
                contraction_values.append(math.sqrt(motion.down[first] * motion.up[second]))
            else:
                expansion_values.append((motion.up[first] + motion.down[second]) * 0.5)
                contraction_values.append((motion.down[first] + motion.up[second]) * 0.5)

    return _population_evidence_python(expansion_values, contraction_values, bounds, config)


def _population_evidence_python(
    expansion_values: list[float],
    contraction_values: list[float],
    bounds: tuple[int, int, int, int],
    config: LoomingConfig,
) -> _RadialEvidence:
    if not expansion_values:
        return _RadialEvidence(0.0, 0.0, 0.0, 0.0)
    active_expansion = [value for value in expansion_values if value >= config.emd_response_threshold]
    active_contraction = [value for value in contraction_values if value >= config.emd_response_threshold]
    left, top, right, bottom = bounds
    perimeter = max(1.0, 2.0 * ((right - left) + (bottom - top)))
    expansion_vote = min(1.0, len(active_expansion) / perimeter)
    contraction_vote = min(1.0, len(active_contraction) / perimeter)
    expansion_strength = sum(active_expansion) / len(active_expansion) if active_expansion else 0.0
    contraction_strength = sum(active_contraction) / len(active_contraction) if active_contraction else 0.0
    if config.use_population_voting:
        expansion = min(1.0, expansion_strength * math.sqrt(expansion_vote))
        contraction = min(1.0, contraction_strength * math.sqrt(contraction_vote))
        support = max(expansion_vote, contraction_vote)
        confidence = min(1.0, support * (0.5 + 0.5 * abs(expansion - contraction)))
    else:
        expansion = min(1.0, expansion_strength)
        contraction = min(1.0, contraction_strength)
        signal = expansion + contraction
        confidence = 0.0 if signal <= 1e-12 else abs(expansion - contraction) / signal
    return _RadialEvidence(expansion, contraction, expansion_vote, confidence)


def _excluded_pair(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    exclude: tuple[int, int, int, int] | None,
) -> bool:
    if exclude is None:
        return False
    left, top, right, bottom = exclude
    first_inside = left <= x1 < right and top <= y1 < bottom
    second_inside = left <= x2 < right and top <= y2 < bottom
    return first_inside or second_inside


def _expand_bounds(
    bounds: tuple[int, int, int, int], config: LoomingConfig
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bounds
    margin_x = max(2, math.ceil((right - left) * config.surround_margin_ratio))
    margin_y = max(2, math.ceil((bottom - top) * config.surround_margin_ratio))
    return (
        max(0, left - margin_x),
        max(0, top - margin_y),
        min(config.width, right + margin_x),
        min(config.height, bottom + margin_y),
    )


def _sum_bounds(
    values: Any, bounds: tuple[int, int, int, int], width: int
) -> float:
    left, top, right, bottom = bounds
    if np is not None:
        return float(values[top:bottom, left:right].sum())
    return sum(values[y * width + x] for y in range(top, bottom) for x in range(left, right))


def _elapsed_ms(started_ns: int) -> float:
    return (time.perf_counter_ns() - started_ns) / 1_000_000.0


__all__ = [
    "LoomingConfig",
    "LoomingDetector",
    "LoomingFusionDecision",
    "LoomingObservation",
    "LoomingScoreDiagnostics",
    "fuse_looming_warning",
]
