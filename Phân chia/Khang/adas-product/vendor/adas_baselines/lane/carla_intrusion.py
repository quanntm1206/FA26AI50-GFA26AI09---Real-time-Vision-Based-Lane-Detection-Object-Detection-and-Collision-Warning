# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/carla_intrusion.py
"""CARLA oracle records and a locked lane-intrusion scenario protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .intrusion import LaneIntrusionEstimate, VehicleProfile, estimate_ground_intrusion


class CarlaLaneIntrusionProtocolError(ValueError):
    """Raised when the CARLA centimetre benchmark protocol is incomplete."""


@dataclass(frozen=True, slots=True)
class CarlaLaneIntrusionFrame:
    frame_id: str
    timestamp_seconds: float
    boundary_group_id: str
    side: str
    lane_boundary_vehicle_points_m: tuple[tuple[float, float, float], ...]
    ego_footprint_vehicle_m: tuple[tuple[float, float], ...]
    camera_calibration: Mapping[str, Any] = field(default_factory=dict)
    scenario_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("frame_id", "boundary_group_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise CarlaLaneIntrusionProtocolError(f"{field_name} must be a non-empty string")
        if isinstance(self.timestamp_seconds, bool) or not isinstance(self.timestamp_seconds, (int, float)) or not math.isfinite(self.timestamp_seconds) or self.timestamp_seconds < 0:
            raise CarlaLaneIntrusionProtocolError("timestamp_seconds must be finite and non-negative")
        if self.side not in {"left", "right"}:
            raise CarlaLaneIntrusionProtocolError("side must be left or right")
        if not self.lane_boundary_vehicle_points_m:
            raise CarlaLaneIntrusionProtocolError("lane boundary ground truth is required")
        if len(self.ego_footprint_vehicle_m) < 3:
            raise CarlaLaneIntrusionProtocolError("ego footprint requires at least three points")
        if not isinstance(self.camera_calibration, Mapping) or not isinstance(self.scenario_metadata, Mapping):
            raise CarlaLaneIntrusionProtocolError("camera_calibration and scenario_metadata must be objects")
        object.__setattr__(self, "lane_boundary_vehicle_points_m", tuple(tuple(float(value) for value in point) for point in self.lane_boundary_vehicle_points_m))
        object.__setattr__(self, "ego_footprint_vehicle_m", tuple(tuple(float(value) for value in point) for point in self.ego_footprint_vehicle_m))
        object.__setattr__(self, "camera_calibration", dict(self.camera_calibration))
        object.__setattr__(self, "scenario_metadata", dict(self.scenario_metadata))


def build_oracle_intrusion(frame: CarlaLaneIntrusionFrame, vehicle_profile: VehicleProfile) -> LaneIntrusionEstimate:
    camera_id = frame.camera_calibration.get("camera_id")
    return estimate_ground_intrusion(
        boundary_group_id=frame.boundary_group_id,
        side=frame.side,
        lane_boundary_ground_points_m=frame.lane_boundary_vehicle_points_m,
        vehicle_profile=vehicle_profile,
        method="calibrated_ipm",
        calibration_id=camera_id if isinstance(camera_id, str) else None,
        uncertainty_m=0.0,
        calibration_valid=isinstance(camera_id, str) and bool(camera_id.strip()),
        road_plane_confidence=1.0,
    )


def load_carla_intrusion_protocol(path: str | Path) -> dict[str, Any]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CarlaLaneIntrusionProtocolError(f"cannot load CARLA protocol: {error}") from error
    required = {"protocol_version", "offsets_cm", "modes", "scenarios"}
    if not isinstance(protocol, dict) or set(protocol) != required:
        raise CarlaLaneIntrusionProtocolError("CARLA protocol fields do not match schema")
    offsets = protocol["offsets_cm"]
    if not isinstance(offsets, list) or 0 not in offsets or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets):
        raise CarlaLaneIntrusionProtocolError("offsets_cm must be an integer array containing zero")
    if offsets != sorted(set(offsets)):
        raise CarlaLaneIntrusionProtocolError("offsets_cm must be sorted and unique")
    if protocol["modes"] != ["oracle", "predicted"]:
        raise CarlaLaneIntrusionProtocolError("modes must contain oracle and predicted in locked order")
    scenarios = protocol["scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        raise CarlaLaneIntrusionProtocolError("at least one scenario is required")
    scenario_fields = {"id", "lane_case", "geometry", "surface", "weather"}
    ids: set[str] = set()
    for scenario in scenarios:
        if not isinstance(scenario, dict) or set(scenario) != scenario_fields:
            raise CarlaLaneIntrusionProtocolError("scenario fields do not match schema")
        if scenario["id"] in ids:
            raise CarlaLaneIntrusionProtocolError("scenario IDs must be unique")
        ids.add(scenario["id"])
    required_lane_cases = {
        "white_solid",
        "white_dashed",
        "yellow_solid",
        "double_yellow_ego_dashed",
        "double_yellow_ego_solid",
    }
    actual_lane_cases = {scenario["lane_case"] for scenario in scenarios}
    if not required_lane_cases.issubset(actual_lane_cases):
        raise CarlaLaneIntrusionProtocolError("CARLA protocol is missing required lane cases")
    return protocol

