from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence


class CameraContractError(ValueError):
    """Raised when a camera frame violates the frozen coordinate contract."""


@dataclass(frozen=True, slots=True)
class CameraFrameContract:
    camera_id: str
    source_width: int
    source_height: int
    crop_left: int
    crop_top: int
    crop_right: int
    crop_bottom: int
    rotation_degrees: int
    stabilization_mode: str
    timestamp_source: str
    model_width: int
    model_height: int

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise CameraContractError("camera_id must be a non-empty string")
        if not isinstance(self.stabilization_mode, str) or not self.stabilization_mode.strip():
            raise CameraContractError("stabilization_mode must be a non-empty string")
        if not isinstance(self.timestamp_source, str) or not self.timestamp_source.strip():
            raise CameraContractError("timestamp_source must be a non-empty string")
        dimensions = (self.source_width, self.source_height, self.model_width, self.model_height)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 1 for value in dimensions):
            raise CameraContractError("source and model dimensions must be integers greater than one")
        if self.rotation_degrees not in {0, 90, 180, 270}:
            raise CameraContractError("rotation_degrees must be 0, 90, 180 or 270")
        if not (0 <= self.crop_left < self.crop_right <= self.source_width):
            raise CameraContractError("horizontal crop must be inside the source image")
        if not (0 <= self.crop_top < self.crop_bottom <= self.source_height):
            raise CameraContractError("vertical crop must be inside the source image")
        if self.crop_width <= 1 or self.crop_height <= 1:
            raise CameraContractError("crop dimensions must be greater than one")

    @property
    def crop_width(self) -> int:
        return self.crop_right - self.crop_left

    @property
    def crop_height(self) -> int:
        return self.crop_bottom - self.crop_top

    @property
    def rotated_width(self) -> int:
        return self.crop_height if self.rotation_degrees in {90, 270} else self.crop_width

    @property
    def rotated_height(self) -> int:
        return self.crop_width if self.rotation_degrees in {90, 270} else self.crop_height

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _point(point: Sequence[float], name: str) -> tuple[float, float]:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise CameraContractError(f"{name} must contain x and y")
        x, y = point
        if isinstance(x, bool) or isinstance(y, bool):
            raise CameraContractError(f"{name} coordinates must be finite numbers")
        try:
            parsed = float(x), float(y)
        except (TypeError, ValueError) as exc:
            raise CameraContractError(f"{name} coordinates must be finite numbers") from exc
        if not all(math.isfinite(value) for value in parsed):
            raise CameraContractError(f"{name} coordinates must be finite numbers")
        return parsed

    def _rotate(self, x: float, y: float) -> tuple[float, float]:
        if self.rotation_degrees == 0:
            return x, y
        if self.rotation_degrees == 90:
            return self.crop_height - 1.0 - y, x
        if self.rotation_degrees == 180:
            return self.crop_width - 1.0 - x, self.crop_height - 1.0 - y
        return y, self.crop_width - 1.0 - x

    def _unrotate(self, x: float, y: float) -> tuple[float, float]:
        if self.rotation_degrees == 0:
            return x, y
        if self.rotation_degrees == 90:
            return y, self.crop_height - 1.0 - x
        if self.rotation_degrees == 180:
            return self.crop_width - 1.0 - x, self.crop_height - 1.0 - y
        return self.crop_width - 1.0 - y, x

    def original_to_model(
        self,
        points: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, float], ...]:
        transformed = []
        scale_x = (self.model_width - 1.0) / (self.rotated_width - 1.0)
        scale_y = (self.model_height - 1.0) / (self.rotated_height - 1.0)
        for index, point in enumerate(points):
            x, y = self._point(point, f"points[{index}]")
            if not (
                self.crop_left <= x < self.crop_right
                and self.crop_top <= y < self.crop_bottom
            ):
                raise CameraContractError(f"points[{index}] is outside the bound crop")
            rotated_x, rotated_y = self._rotate(x - self.crop_left, y - self.crop_top)
            transformed.append((rotated_x * scale_x, rotated_y * scale_y))
        return tuple(transformed)

    def model_to_original(
        self,
        points: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, float], ...]:
        restored = []
        scale_x = (self.rotated_width - 1.0) / (self.model_width - 1.0)
        scale_y = (self.rotated_height - 1.0) / (self.model_height - 1.0)
        for index, point in enumerate(points):
            x, y = self._point(point, f"points[{index}]")
            if not (0.0 <= x <= self.model_width - 1.0 and 0.0 <= y <= self.model_height - 1.0):
                raise CameraContractError(f"points[{index}] is outside the model image")
            crop_x, crop_y = self._unrotate(x * scale_x, y * scale_y)
            restored.append((crop_x + self.crop_left, crop_y + self.crop_top))
        return tuple(restored)


__all__ = ["CameraContractError", "CameraFrameContract"]
