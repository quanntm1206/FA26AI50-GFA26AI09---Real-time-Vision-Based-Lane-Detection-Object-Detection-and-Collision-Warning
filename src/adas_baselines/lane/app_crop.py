"""App live-crop geometry — port of Kotlin ``CropSpec`` (LaneTeach.kt).

Matches ``AdasPipeline`` / ``ProtoActivity`` default ``cropTopFraction = 0.17``:
``CropSpec(bitmap.width, bitmap.height, cropTopFraction)`` then
``Rect(0, crop.top, width, crop.bottom)``.
"""

from __future__ import annotations

from dataclasses import dataclass

# ProtoActivity / AdasPipeline default
DEFAULT_CROP_TOP_FRACTION = 0.17

# LaneTeach.CropSpec.CULANE_ASPECT
CULANE_ASPECT = 1640.0 / 590.0

# LaneTeach.CropSpec.REF_FRACTIONS
REF_FRACTIONS = (0.80, 0.85, 0.90, 0.95)


@dataclass(frozen=True, slots=True)
class CropSpec:
    """Processing window inside the analysis frame (lane model sees only this crop)."""

    width: int
    height: int
    top_fraction: float

    @property
    def crop_height(self) -> int:
        return min(self.height, int(self.width / CULANE_ASPECT))

    @property
    def top(self) -> int:
        # Kotlin: (topFraction * height).toInt().coerceIn(0, height - cropHeight)
        raw = int(self.top_fraction * self.height)
        hi = self.height - self.crop_height
        return max(0, min(raw, hi))

    @property
    def bottom(self) -> int:
        return self.top + self.crop_height

    def reference_rows(self) -> list[float]:
        """Reference rows (analysis pixels) in the near field of the crop."""
        return [self.top + frac * self.crop_height for frac in REF_FRACTIONS]

    def as_dict(self) -> dict[str, float | int]:
        return {
            "width": self.width,
            "height": self.height,
            "top_fraction": self.top_fraction,
            "top": self.top,
            "crop_height": self.crop_height,
            "bottom": self.bottom,
        }
