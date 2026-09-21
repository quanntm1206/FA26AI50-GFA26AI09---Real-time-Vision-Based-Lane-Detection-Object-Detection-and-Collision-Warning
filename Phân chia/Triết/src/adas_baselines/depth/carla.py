"""CARLA recorder-neutral metadata structures for oracle evaluation.

LOCKED PROTOCOL: oracle and predicted data must remain separated. Do not expose
simulator ground truth to predicted-mode model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from adas_baselines.contracts import FrameRecord, Timing, _json_native, _relative_path, _text


@dataclass(frozen=True, slots=True)
class CarlaFrame:
    frame_id: str
    timestamp_seconds: float
    rgb_path: str
    depth_path: str
    collision: bool
    ego_speed_mps: float
    objects: tuple[Mapping[str, Any], ...] = ()
    camera_calibration: Mapping[str, Any] = field(default_factory=dict)
    scenario_metadata: Mapping[str, Any] = field(default_factory=dict)
    ego_transform: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.frame_id, "frame_id")
        if isinstance(self.timestamp_seconds, bool) or not isinstance(self.timestamp_seconds, (int, float)) or not math.isfinite(self.timestamp_seconds) or self.timestamp_seconds < 0:
            raise ValueError("timestamp_seconds must be finite and non-negative")
        object.__setattr__(self, "rgb_path", _relative_path(self.rgb_path, "rgb_path"))
        object.__setattr__(self, "depth_path", _relative_path(self.depth_path, "depth_path"))
        if type(self.collision) is not bool:
            raise ValueError("collision must be a boolean")
        if isinstance(self.ego_speed_mps, bool) or not isinstance(self.ego_speed_mps, (int, float)) or not math.isfinite(self.ego_speed_mps) or self.ego_speed_mps < 0:
            raise ValueError("ego_speed_mps must be finite and non-negative")
        if not isinstance(self.objects, (tuple, list)) or any(not isinstance(item, Mapping) for item in self.objects):
            raise ValueError("objects must contain mappings")
        object.__setattr__(self, "objects", tuple(_json_native(dict(item), "objects") for item in self.objects))
        for name in ("camera_calibration", "scenario_metadata", "ego_transform"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be an object")
            object.__setattr__(self, name, _json_native(dict(value), name))


def build_carla_frame_record(frame: CarlaFrame) -> FrameRecord:
    """Build the model-input record; oracle ground truth stays in separate metadata."""
    return FrameRecord(
        frame_id=frame.frame_id,
        timestamp_seconds=frame.timestamp_seconds,
        depth=None,
        timing=Timing(),
    )


def build_carla_oracle_metadata(frame: CarlaFrame) -> dict[str, Any]:
    """Serialize simulator truth separately so predicted mode cannot consume it accidentally."""
    return {
        "frame_id": frame.frame_id,
        "timestamp_seconds": frame.timestamp_seconds,
        "rgb_path": frame.rgb_path,
        "depth_path": frame.depth_path,
        "collision": frame.collision,
        "ego_speed_mps": frame.ego_speed_mps,
        "objects": [dict(item) for item in frame.objects],
        "camera_calibration": dict(frame.camera_calibration),
        "scenario_metadata": dict(frame.scenario_metadata),
        "ego_transform": dict(frame.ego_transform),
    }
