# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/legal.py
"""Vietnam lane-marking semantics and fail-closed QCVN warning rules.

The canonical output contract remains unchanged. These records are written to
a versioned sidecar and joined with lane polylines during integration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence


COLORS = {"white", "yellow", "other", "unknown"}
STYLES = {"solid", "dashed", "unknown"}
REVIEW_STATUSES = {"pending", "approved", "rejected"}
MULTIPLICITIES = {"single", "double", "unknown"}
EGO_RELATIONS = {"left_boundary", "right_boundary", "other"}
DIRECTION_ROLES = {
    "same_direction_separator",
    "opposite_direction_divider",
    "road_edge",
    "unknown",
}


class LaneLegalValidationError(ValueError):
    """Raised when Lane Legal annotations are incomplete or inconsistent."""


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LaneLegalValidationError(f"{field} must be a non-empty string")
    return value


def _point(value: Sequence[Any], field: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise LaneLegalValidationError(f"{field} must contain x and y")
    x, y = value
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in (x, y)):
        raise LaneLegalValidationError(f"{field} coordinates must be finite numbers")
    if x < 0 or y < 0:
        raise LaneLegalValidationError(f"{field} coordinates must be non-negative")
    return float(x), float(y)


def _points(
    values: Sequence[Sequence[Any]] | None,
    field: str,
    *,
    minimum: int,
    image_size: tuple[int, int] | None,
) -> tuple[tuple[float, float], ...] | None:
    if values is None:
        return None
    if not isinstance(values, (tuple, list)) or len(values) < minimum:
        raise LaneLegalValidationError(f"{field} must contain at least {minimum} points")
    normalized = tuple(_point(value, f"{field}[{index}]") for index, value in enumerate(values))
    if image_size is not None:
        width, height = image_size
        if any(x >= width or y >= height for x, y in normalized):
            raise LaneLegalValidationError(f"{field} must stay inside the image")
    return normalized


@dataclass(frozen=True, slots=True)
class LaneMarking:
    marking_id: str
    boundary_group_id: str
    polyline_px: tuple[tuple[float, float], ...]
    color: str
    style: str
    occluded: bool
    truncated: bool
    review_status: str
    visible_marking_polygon_px: tuple[tuple[float, float], ...] | None = None
    near_edge_polyline_px: tuple[tuple[float, float], ...] | None = None
    far_edge_polyline_px: tuple[tuple[float, float], ...] | None = None
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _text(self.marking_id, "marking_id")
        _text(self.boundary_group_id, "boundary_group_id")
        if self.color not in COLORS:
            raise LaneLegalValidationError(f"unsupported color: {self.color}")
        if self.style not in STYLES:
            raise LaneLegalValidationError(f"unsupported style: {self.style}")
        if self.review_status not in REVIEW_STATUSES:
            raise LaneLegalValidationError(f"unsupported review_status: {self.review_status}")
        if type(self.occluded) is not bool or type(self.truncated) is not bool:
            raise LaneLegalValidationError("occluded and truncated must be booleans")
        if self.image_size is not None:
            width, height = self.image_size
            if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
                raise LaneLegalValidationError("image_size must contain positive integers")
        object.__setattr__(self, "polyline_px", _points(self.polyline_px, "polyline_px", minimum=2, image_size=self.image_size))
        object.__setattr__(
            self,
            "visible_marking_polygon_px",
            _points(self.visible_marking_polygon_px, "visible_marking_polygon_px", minimum=3, image_size=self.image_size),
        )
        object.__setattr__(
            self,
            "near_edge_polyline_px",
            _points(self.near_edge_polyline_px, "near_edge_polyline_px", minimum=2, image_size=self.image_size),
        )
        object.__setattr__(
            self,
            "far_edge_polyline_px",
            _points(self.far_edge_polyline_px, "far_edge_polyline_px", minimum=2, image_size=self.image_size),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("image_size", None)
        return value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, image_size: tuple[int, int]) -> "LaneMarking":
        allowed = {
            "marking_id",
            "boundary_group_id",
            "polyline_px",
            "color",
            "style",
            "occluded",
            "truncated",
            "review_status",
            "visible_marking_polygon_px",
            "near_edge_polyline_px",
            "far_edge_polyline_px",
        }
        required = allowed - {"visible_marking_polygon_px", "near_edge_polyline_px", "far_edge_polyline_px"}
        if not isinstance(data, Mapping) or set(data) - allowed or not required.issubset(data):
            raise LaneLegalValidationError("lane marking has missing or unknown fields")
        return cls(**dict(data), image_size=image_size)


@dataclass(frozen=True, slots=True)
class BoundaryGroup:
    boundary_group_id: str
    marking_ids: tuple[str, ...]
    multiplicity: str
    ego_relation: str
    ego_side_marking_id: str | None
    direction_role: str

    def __post_init__(self) -> None:
        _text(self.boundary_group_id, "boundary_group_id")
        if not isinstance(self.marking_ids, (tuple, list)) or not self.marking_ids:
            raise LaneLegalValidationError("marking_ids must be a non-empty array")
        ids = tuple(_text(value, "marking_ids") for value in self.marking_ids)
        if len(ids) != len(set(ids)):
            raise LaneLegalValidationError("marking_ids must be unique")
        object.__setattr__(self, "marking_ids", ids)
        if self.multiplicity not in MULTIPLICITIES:
            raise LaneLegalValidationError(f"unsupported multiplicity: {self.multiplicity}")
        if self.ego_relation not in EGO_RELATIONS:
            raise LaneLegalValidationError(f"unsupported ego_relation: {self.ego_relation}")
        if self.direction_role not in DIRECTION_ROLES:
            raise LaneLegalValidationError(f"unsupported direction_role: {self.direction_role}")
        if self.ego_side_marking_id is not None and self.ego_side_marking_id not in ids:
            raise LaneLegalValidationError("ego_side_marking_id must reference a marking in the group")
        if self.multiplicity == "single" and len(ids) != 1:
            raise LaneLegalValidationError("single boundary groups must contain exactly one marking")
        if self.multiplicity == "double" and len(ids) != 2:
            raise LaneLegalValidationError("double boundary groups must contain exactly two markings")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoundaryGroup":
        fields = {
            "boundary_group_id",
            "marking_ids",
            "multiplicity",
            "ego_relation",
            "ego_side_marking_id",
            "direction_role",
        }
        if not isinstance(data, Mapping) or set(data) != fields:
            raise LaneLegalValidationError("boundary group fields do not match schema")
        return cls(**dict(data))


@dataclass(frozen=True, slots=True)
class LaneLegalFrame:
    frame_id: str
    width: int
    height: int
    markings: tuple[LaneMarking, ...]
    boundary_groups: tuple[BoundaryGroup, ...]

    def __post_init__(self) -> None:
        _text(self.frame_id, "frame_id")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (self.width, self.height)):
            raise LaneLegalValidationError("width and height must be positive integers")
        markings = tuple(self.markings)
        groups = tuple(self.boundary_groups)
        marking_by_id = {item.marking_id: item for item in markings}
        if len(marking_by_id) != len(markings):
            raise LaneLegalValidationError("marking_id values must be unique per frame")
        group_by_id = {item.boundary_group_id: item for item in groups}
        if len(group_by_id) != len(groups):
            raise LaneLegalValidationError("boundary_group_id values must be unique per frame")
        for marking in markings:
            if marking.boundary_group_id not in group_by_id:
                raise LaneLegalValidationError(f"marking references unknown boundary group: {marking.marking_id}")
        for group in groups:
            for marking_id in group.marking_ids:
                if marking_id not in marking_by_id:
                    raise LaneLegalValidationError(f"boundary group references unknown marking: {marking_id}")
                if marking_by_id[marking_id].boundary_group_id != group.boundary_group_id:
                    raise LaneLegalValidationError("marking and boundary group IDs are inconsistent")
        object.__setattr__(self, "markings", markings)
        object.__setattr__(self, "boundary_groups", groups)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "width": self.width,
            "height": self.height,
            "markings": [item.to_dict() for item in self.markings],
            "boundary_groups": [item.to_dict() for item in self.boundary_groups],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LaneLegalFrame":
        fields = {"frame_id", "width", "height", "markings", "boundary_groups"}
        if not isinstance(data, Mapping) or set(data) != fields:
            raise LaneLegalValidationError("lane legal frame fields do not match schema")
        width, height = data["width"], data["height"]
        if not isinstance(data["markings"], list) or not isinstance(data["boundary_groups"], list):
            raise LaneLegalValidationError("markings and boundary_groups must be arrays")
        return cls(
            frame_id=data["frame_id"],
            width=width,
            height=height,
            markings=tuple(LaneMarking.from_dict(item, image_size=(width, height)) for item in data["markings"]),
            boundary_groups=tuple(BoundaryGroup.from_dict(item) for item in data["boundary_groups"]),
        )


@dataclass(frozen=True, slots=True)
class LegalDecision:
    frame_id: str
    boundary_group_id: str
    crossing_allowed_from_ego: bool | None
    warning_type: str
    legal_rule_id: str | None
    derivation_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def derive_legal_decision(
    frame_id: str,
    group: BoundaryGroup,
    markings: Mapping[str, LaneMarking],
) -> LegalDecision:
    """Apply the approved white/yellow and ego-side solid/dashed truth table."""

    if group.ego_side_marking_id is None or group.ego_side_marking_id not in markings:
        return LegalDecision(frame_id, group.boundary_group_id, None, "unknown", None, "ego-side marking is unknown")
    marking = markings[group.ego_side_marking_id]
    key = (marking.color, marking.style, group.direction_role)
    rules = {
        ("white", "solid", "same_direction_separator"): (False, "lane_departure", "QCVN_WHITE_SOLID"),
        ("white", "dashed", "same_direction_separator"): (True, "none", "QCVN_WHITE_DASHED"),
        ("yellow", "solid", "opposite_direction_divider"): (False, "opposite_direction", "QCVN_YELLOW_SOLID"),
        ("yellow", "dashed", "opposite_direction_divider"): (True, "none", "QCVN_YELLOW_DASHED_SIDE"),
    }
    rule = rules.get(key)
    if rule is None:
        return LegalDecision(
            frame_id,
            group.boundary_group_id,
            None,
            "unknown",
            None,
            f"unsupported or insufficient semantics: color={marking.color}, style={marking.style}, direction={group.direction_role}",
        )
    allowed, warning, rule_id = rule
    return LegalDecision(
        frame_id,
        group.boundary_group_id,
        allowed,
        warning,
        rule_id,
        f"ego-side marking is {marking.color} {marking.style}; direction={group.direction_role}",
    )


def classify_lane_warning(decision: LegalDecision, *, signed_intrusion_m: float | None) -> str:
    """Emit a legal warning only after the vehicle edge crosses the boundary."""

    if signed_intrusion_m is None:
        return "unknown"
    if isinstance(signed_intrusion_m, bool) or not isinstance(signed_intrusion_m, (int, float)) or not math.isfinite(signed_intrusion_m):
        raise LaneLegalValidationError("signed_intrusion_m must be finite or null")
    if signed_intrusion_m <= 0:
        return "none"
    if decision.crossing_allowed_from_ego is True:
        return "none"
    if decision.crossing_allowed_from_ego is False:
        return decision.warning_type
    return "unknown"

