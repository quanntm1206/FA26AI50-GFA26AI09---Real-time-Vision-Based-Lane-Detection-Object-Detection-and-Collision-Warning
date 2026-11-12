# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/contracts_v2.py
"""Version 2 runtime contracts for metric range and lane-position outputs.

Version 1 remains unchanged because existing baseline artifacts and adapters rely
on its strict schema. ``FrameRecordV2.from_v1`` is the explicit compatibility
boundary for upgrading an in-memory v1 record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .contracts import (
    DepthArtifact,
    Detection,
    FrameRecord,
    LaneEstimate,
    RiskAssessment,
    Timing,
    ValidationError,
    _dict,
    _list,
    _non_negative_int,
    _number,
    _text,
)

CONTRACT_VERSION_V2 = "2.0"


class ContractV2:
    """Base class for JSON-native strict v2 contracts."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _optional_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _number(value, name, minimum=minimum, maximum=maximum)


def _timestamp_ns(value: Any) -> int:
    return _non_negative_int(value, "timestamp_ns")


def _tuple_of_text(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValidationError(f"{name} must be an array")
    return tuple(_text(item, name) for item in value)


def _optional_vector(
    value: Any,
    name: str,
    length: int,
    *,
    minimum: float | None = None,
) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValidationError(f"{name} must contain {length} numbers or null")
    return tuple(_number(item, f"{name}[{index}]", minimum=minimum) for index, item in enumerate(value))


@dataclass(frozen=True, slots=True)
class RangeAuxEstimate(ContractV2):
    track_id: str
    broad_class: str
    size_family: str | None
    size_family_confidence: float | None
    dimensions_m: tuple[float, float, float] | None
    dimensions_sigma_m: tuple[float, float, float] | None
    yaw_deg: float | None
    yaw_sigma_deg: float | None
    contact_point_px: tuple[float, float] | None
    contact_point_sigma_px: float | None
    timestamp_ns: int

    def __post_init__(self) -> None:
        _text(self.track_id, "track_id")
        if self.broad_class not in {"person", "bicycle", "motorcycle", "car", "bus", "truck"}:
            raise ValidationError("broad_class must be a supported risk-object class")
        if self.size_family is not None:
            _text(self.size_family, "size_family")
        object.__setattr__(
            self,
            "size_family_confidence",
            _optional_number(self.size_family_confidence, "size_family_confidence", minimum=0, maximum=1),
        )
        dimensions = _optional_vector(self.dimensions_m, "dimensions_m", 3, minimum=0)
        if dimensions is not None and any(value == 0 for value in dimensions):
            raise ValidationError("dimensions_m values must be > 0")
        object.__setattr__(self, "dimensions_m", dimensions)
        dimension_sigmas = _optional_vector(self.dimensions_sigma_m, "dimensions_sigma_m", 3, minimum=0)
        object.__setattr__(self, "dimensions_sigma_m", dimension_sigmas)
        object.__setattr__(self, "yaw_deg", _optional_number(self.yaw_deg, "yaw_deg"))
        object.__setattr__(self, "yaw_sigma_deg", _optional_number(self.yaw_sigma_deg, "yaw_sigma_deg", minimum=0))
        object.__setattr__(self, "contact_point_px", _optional_vector(self.contact_point_px, "contact_point_px", 2))
        object.__setattr__(
            self,
            "contact_point_sigma_px",
            _optional_number(self.contact_point_sigma_px, "contact_point_sigma_px", minimum=0),
        )
        object.__setattr__(self, "timestamp_ns", _timestamp_ns(self.timestamp_ns))

    @classmethod
    def from_dict(cls, data: Any) -> RangeAuxEstimate:
        fields = {
            "track_id", "broad_class", "size_family", "size_family_confidence",
            "dimensions_m", "dimensions_sigma_m", "yaw_deg", "yaw_sigma_deg",
            "contact_point_px", "contact_point_sigma_px", "timestamp_ns",
        }
        return cls(**_dict(data, fields, fields, "range auxiliary estimate"))


@dataclass(frozen=True, slots=True)
class GeometricRangeEstimate(ContractV2):
    track_id: str
    range_longitudinal_m: float | None
    range_lateral_m: float | None
    range_sigma_m: float | None
    size_range_m: float | None
    ground_plane_range_m: float | None
    temporal_range_m: float | None
    valid_cues: tuple[str, ...]
    confidence: float
    stale: bool
    reason_codes: tuple[str, ...]
    timestamp_ns: int

    def __post_init__(self) -> None:
        _text(self.track_id, "track_id")
        for name in (
            "range_longitudinal_m", "range_sigma_m", "size_range_m",
            "ground_plane_range_m", "temporal_range_m",
        ):
            value = _optional_number(getattr(self, name), name, minimum=0)
            if value == 0:
                raise ValidationError(f"{name} must be > 0 or null")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "range_lateral_m", _optional_number(self.range_lateral_m, "range_lateral_m"))
        object.__setattr__(self, "valid_cues", _tuple_of_text(self.valid_cues, "valid_cues"))
        object.__setattr__(self, "confidence", _number(self.confidence, "confidence", minimum=0, maximum=1))
        if type(self.stale) is not bool:
            raise ValidationError("stale must be a boolean")
        object.__setattr__(self, "reason_codes", _tuple_of_text(self.reason_codes, "reason_codes"))
        object.__setattr__(self, "timestamp_ns", _timestamp_ns(self.timestamp_ns))

    @classmethod
    def from_dict(cls, data: Any) -> GeometricRangeEstimate:
        fields = {
            "track_id", "range_longitudinal_m", "range_lateral_m", "range_sigma_m",
            "size_range_m", "ground_plane_range_m", "temporal_range_m", "valid_cues",
            "confidence", "stale", "reason_codes", "timestamp_ns",
        }
        return cls(**_dict(data, fields, fields, "geometric range estimate"))


@dataclass(frozen=True, slots=True)
class TrackLaneRelation(ContractV2):
    track_id: str
    relation: str
    lane_interval_m: tuple[float, float] | None
    current_lateral_interval_m: tuple[float, float] | None
    predicted_lateral_interval_m: tuple[float, float] | None
    prediction_horizon_s: float
    freshness_ms: float | None
    uncertainty_m: float | None
    reason_codes: tuple[str, ...]
    timestamp_ns: int

    def __post_init__(self) -> None:
        _text(self.track_id, "track_id")
        valid_relations = {"SAME_LANE", "ADJACENT", "CUT_IN", "OUTSIDE_COVERAGE", "UNKNOWN"}
        if self.relation not in valid_relations:
            raise ValidationError(f"relation must be one of {', '.join(sorted(valid_relations))}")
        for name in (
            "lane_interval_m",
            "current_lateral_interval_m",
            "predicted_lateral_interval_m",
        ):
            interval = _optional_vector(getattr(self, name), name, 2)
            if interval is not None and interval[0] > interval[1]:
                raise ValidationError(f"{name} must be ordered [minimum, maximum]")
            object.__setattr__(self, name, interval)
        object.__setattr__(
            self,
            "prediction_horizon_s",
            _number(self.prediction_horizon_s, "prediction_horizon_s", minimum=0),
        )
        object.__setattr__(self, "freshness_ms", _optional_number(self.freshness_ms, "freshness_ms", minimum=0))
        object.__setattr__(self, "uncertainty_m", _optional_number(self.uncertainty_m, "uncertainty_m", minimum=0))
        object.__setattr__(self, "reason_codes", _tuple_of_text(self.reason_codes, "reason_codes"))
        object.__setattr__(self, "timestamp_ns", _timestamp_ns(self.timestamp_ns))

    @classmethod
    def from_dict(cls, data: Any) -> TrackLaneRelation:
        fields = {
            "track_id", "relation", "lane_interval_m", "current_lateral_interval_m",
            "predicted_lateral_interval_m", "prediction_horizon_s", "freshness_ms",
            "uncertainty_m", "reason_codes", "timestamp_ns",
        }
        return cls(**_dict(data, fields, fields, "track lane relation"))


@dataclass(frozen=True, slots=True)
class LanePositionEstimate(ContractV2):
    lane_width_m: float | None
    center_offset_m: float | None
    left_clearance_m: float | None
    right_clearance_m: float | None
    left_intrusion_m: float | None
    right_intrusion_m: float | None
    correction_to_center_m: float | None
    heading_error_deg: float | None
    lateral_velocity_mps: float | None
    time_to_lane_crossing_s: float | None
    uncertainty_m: float | None
    state: str
    reason_codes: tuple[str, ...]
    timestamp_ns: int

    def __post_init__(self) -> None:
        positive_optional = {"lane_width_m", "time_to_lane_crossing_s", "uncertainty_m"}
        non_negative_optional = {"left_intrusion_m", "right_intrusion_m"}
        all_numbers = (
            "lane_width_m", "center_offset_m", "left_clearance_m", "right_clearance_m",
            "left_intrusion_m", "right_intrusion_m", "correction_to_center_m",
            "heading_error_deg", "lateral_velocity_mps", "time_to_lane_crossing_s",
            "uncertainty_m",
        )
        for name in all_numbers:
            minimum = 0 if name in positive_optional | non_negative_optional else None
            value = _optional_number(getattr(self, name), name, minimum=minimum)
            if name == "lane_width_m" and value == 0:
                raise ValidationError("lane_width_m must be > 0 or null")
            object.__setattr__(self, name, value)
        valid_states = {
            "UNKNOWN", "CENTERED", "APPROACHING_LEFT", "APPROACHING_RIGHT",
            "INTRUDING_LEFT", "INTRUDING_RIGHT", "SEVERE", "RECOVERING",
        }
        if self.state not in valid_states:
            raise ValidationError(f"state must be one of {', '.join(sorted(valid_states))}")
        object.__setattr__(self, "reason_codes", _tuple_of_text(self.reason_codes, "reason_codes"))
        object.__setattr__(self, "timestamp_ns", _timestamp_ns(self.timestamp_ns))

    @classmethod
    def from_dict(cls, data: Any) -> LanePositionEstimate:
        fields = {
            "lane_width_m", "center_offset_m", "left_clearance_m", "right_clearance_m",
            "left_intrusion_m", "right_intrusion_m", "correction_to_center_m",
            "heading_error_deg", "lateral_velocity_mps", "time_to_lane_crossing_s",
            "uncertainty_m", "state", "reason_codes", "timestamp_ns",
        }
        return cls(**_dict(data, fields, fields, "lane position estimate"))


@dataclass(frozen=True, slots=True)
class LaneAlert(ContractV2):
    side: str | None
    position_severity: str
    legal_severity: str
    intrusion_cm: float | None
    correction_direction: str | None
    correction_cm_rounded: int | None
    audio_allowed: bool
    haptic_allowed: bool
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.side not in {None, "left", "right"}:
            raise ValidationError("side must be left, right, or null")
        _text(self.position_severity, "position_severity")
        _text(self.legal_severity, "legal_severity")
        object.__setattr__(self, "intrusion_cm", _optional_number(self.intrusion_cm, "intrusion_cm", minimum=0))
        if self.correction_direction not in {None, "left", "right"}:
            raise ValidationError("correction_direction must be left, right, or null")
        if self.correction_cm_rounded is not None:
            value = _non_negative_int(self.correction_cm_rounded, "correction_cm_rounded")
            if value % 5:
                raise ValidationError("correction_cm_rounded must use 5 cm increments")
        for name in ("audio_allowed", "haptic_allowed"):
            if type(getattr(self, name)) is not bool:
                raise ValidationError(f"{name} must be a boolean")
        object.__setattr__(self, "reason_codes", _tuple_of_text(self.reason_codes, "reason_codes"))

    @classmethod
    def from_dict(cls, data: Any) -> LaneAlert:
        fields = {
            "side", "position_severity", "legal_severity", "intrusion_cm",
            "correction_direction", "correction_cm_rounded", "audio_allowed",
            "haptic_allowed", "reason_codes",
        }
        return cls(**_dict(data, fields, fields, "lane alert"))


@dataclass(frozen=True, slots=True)
class FrameRecordV2(ContractV2):
    frame_id: str
    timestamp_ns: int
    lanes: LaneEstimate | None = None
    detections: tuple[Detection, ...] = ()
    depth: DepthArtifact | None = None
    risk: RiskAssessment | None = None
    timing: Timing = field(default_factory=Timing)
    range_aux_estimates: tuple[RangeAuxEstimate, ...] = ()
    geometric_ranges: tuple[GeometricRangeEstimate, ...] = ()
    track_lane_relations: tuple[TrackLaneRelation, ...] = ()
    lane_position: LanePositionEstimate | None = None
    lane_alert: LaneAlert | None = None
    contract_version: str = CONTRACT_VERSION_V2

    def __post_init__(self) -> None:
        _text(self.frame_id, "frame_id")
        object.__setattr__(self, "timestamp_ns", _timestamp_ns(self.timestamp_ns))
        if self.contract_version != CONTRACT_VERSION_V2:
            raise ValidationError(f"unsupported contract_version: {self.contract_version!r}")
        if self.lanes is not None and not isinstance(self.lanes, LaneEstimate):
            raise ValidationError("lanes must be a LaneEstimate or null")
        self._normalize_tuple("detections", Detection)
        if self.depth is not None and not isinstance(self.depth, DepthArtifact):
            raise ValidationError("depth must be a DepthArtifact or null")
        if self.risk is not None and not isinstance(self.risk, RiskAssessment):
            raise ValidationError("risk must be a RiskAssessment or null")
        if not isinstance(self.timing, Timing):
            raise ValidationError("timing must be a Timing")
        self._normalize_tuple("range_aux_estimates", RangeAuxEstimate)
        self._normalize_tuple("geometric_ranges", GeometricRangeEstimate)
        self._normalize_tuple("track_lane_relations", TrackLaneRelation)
        if self.lane_position is not None and not isinstance(self.lane_position, LanePositionEstimate):
            raise ValidationError("lane_position must be a LanePositionEstimate or null")
        if self.lane_alert is not None and not isinstance(self.lane_alert, LaneAlert):
            raise ValidationError("lane_alert must be a LaneAlert or null")

    def _normalize_tuple(self, name: str, expected_type: type[Any]) -> None:
        value = getattr(self, name)
        if not isinstance(value, (tuple, list)) or any(not isinstance(item, expected_type) for item in value):
            raise ValidationError(f"{name} must contain {expected_type.__name__} values")
        object.__setattr__(self, name, tuple(value))

    @classmethod
    def from_v1(
        cls,
        record: FrameRecord,
        *,
        range_aux_estimates: tuple[RangeAuxEstimate, ...] = (),
        geometric_ranges: tuple[GeometricRangeEstimate, ...] = (),
        track_lane_relations: tuple[TrackLaneRelation, ...] = (),
        lane_position: LanePositionEstimate | None = None,
        lane_alert: LaneAlert | None = None,
    ) -> FrameRecordV2:
        if not isinstance(record, FrameRecord):
            raise TypeError("record must be a FrameRecord")
        return cls(
            frame_id=record.frame_id,
            timestamp_ns=round(record.timestamp_seconds * 1_000_000_000),
            lanes=record.lanes,
            detections=record.detections,
            depth=record.depth,
            risk=record.risk,
            timing=record.timing,
            range_aux_estimates=range_aux_estimates,
            geometric_ranges=geometric_ranges,
            track_lane_relations=track_lane_relations,
            lane_position=lane_position,
            lane_alert=lane_alert,
        )

    @classmethod
    def from_dict(cls, data: Any) -> FrameRecordV2:
        fields = {
            "contract_version", "frame_id", "timestamp_ns", "lanes", "detections",
            "depth", "risk", "timing", "range_aux_estimates", "geometric_ranges",
            "track_lane_relations", "lane_position", "lane_alert",
        }
        values = _dict(data, fields, {"contract_version", "frame_id", "timestamp_ns"}, "v2 frame record")
        if values["contract_version"] != CONTRACT_VERSION_V2:
            raise ValidationError(f"unsupported contract_version: {values['contract_version']!r}")
        values["lanes"] = None if values.get("lanes") is None else LaneEstimate.from_dict(values["lanes"])
        values["detections"] = tuple(
            Detection.from_dict(item) for item in _list(values.get("detections", []), "detections")
        )
        values["depth"] = None if values.get("depth") is None else DepthArtifact.from_dict(values["depth"])
        values["risk"] = None if values.get("risk") is None else RiskAssessment.from_dict(values["risk"])
        values["timing"] = Timing.from_dict(values.get("timing", {}))
        values["range_aux_estimates"] = tuple(
            RangeAuxEstimate.from_dict(item)
            for item in _list(values.get("range_aux_estimates", []), "range_aux_estimates")
        )
        values["geometric_ranges"] = tuple(
            GeometricRangeEstimate.from_dict(item)
            for item in _list(values.get("geometric_ranges", []), "geometric_ranges")
        )
        values["track_lane_relations"] = tuple(
            TrackLaneRelation.from_dict(item)
            for item in _list(values.get("track_lane_relations", []), "track_lane_relations")
        )
        values["lane_position"] = (
            None if values.get("lane_position") is None else LanePositionEstimate.from_dict(values["lane_position"])
        )
        values["lane_alert"] = None if values.get("lane_alert") is None else LaneAlert.from_dict(values["lane_alert"])
        return cls(**values)


__all__ = [
    "CONTRACT_VERSION_V2",
    "FrameRecordV2",
    "GeometricRangeEstimate",
    "LaneAlert",
    "LanePositionEstimate",
    "RangeAuxEstimate",
    "TrackLaneRelation",
]
