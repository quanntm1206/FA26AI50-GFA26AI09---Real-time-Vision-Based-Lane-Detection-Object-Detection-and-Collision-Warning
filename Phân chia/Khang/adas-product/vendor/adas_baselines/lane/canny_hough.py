# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/canny_hough.py
"""Dependency-light Canny + ROI + probabilistic Hough lane baseline."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import importlib
import math
from time import perf_counter
from typing import Any

from adas_baselines.adapters import BaseAdapter
from adas_baselines.contracts import FrameRecord, LaneEstimate, LanePoint, Timing


def _is_sequence_like(value: Any) -> bool:
    return not isinstance(value, (str, bytes)) and hasattr(value, "__len__") and hasattr(value, "__getitem__")


def _flatten_segment(segment: Any) -> tuple[float, float, float, float]:
    while _is_sequence_like(segment) and len(segment) == 1:
        segment = segment[0]
    if (
        _is_sequence_like(segment)
        and len(segment) == 2
        and all(_is_sequence_like(point) and len(point) == 2 for point in segment)
    ):
        segment = (*segment[0], *segment[1])
    if not _is_sequence_like(segment) or len(segment) != 4:
        raise ValueError("each Hough segment must contain x1, y1, x2, y2")
    return tuple(float(value) for value in segment)  # type: ignore[return-value]


def _fit_side(
    lines: list[tuple[float, float, float, float]], *, y_bottom: float, y_top: float, width: int, height: int
) -> tuple[LanePoint, ...]:
    if not lines:
        return ()
    weighted_slopes: list[tuple[float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        dx = x2 - x1
        if abs(dx) < 1e-9:
            continue
        slope = (y2 - y1) / dx
        intercept = y1 - slope * x1
        weight = math.hypot(dx, y2 - y1)
        weighted_slopes.append((slope, intercept, weight))
    if not weighted_slopes:
        return ()
    total_weight = sum(item[2] for item in weighted_slopes)
    slope = sum(item[0] * item[2] for item in weighted_slopes) / total_weight
    intercept = sum(item[1] * item[2] for item in weighted_slopes) / total_weight
    if abs(slope) < 1e-9:
        return ()

    def point_at(y: float) -> LanePoint:
        x = min(max((y - intercept) / slope, 0.0), width - 1.0)
        return LanePoint(x / (width - 1), y / (height - 1))

    return (point_at(y_bottom), point_at(y_top))


def segments_to_lane_estimate(
    segments: Iterable[Any] | None, *, width: int, height: int, roi_top: float = 0.6, minimum_abs_slope: float = 0.3
) -> LaneEstimate:
    """Aggregate raw Hough segments into normalized left/right lane endpoints."""
    if width < 2 or height < 2:
        raise ValueError("width and height must both be at least 2")
    if not 0.0 < roi_top < 1.0:
        raise ValueError("roi_top must be between 0 and 1")
    center = (width - 1) / 2
    left: list[tuple[float, float, float, float]] = []
    right: list[tuple[float, float, float, float]] = []
    for raw_segment in (() if segments is None else segments):
        line = _flatten_segment(raw_segment)
        x1, y1, x2, y2 = line
        dx = x2 - x1
        if abs(dx) < 1e-9:
            continue
        slope = (y2 - y1) / dx
        midpoint = (x1 + x2) / 2
        if abs(slope) < minimum_abs_slope:
            continue
        if slope < 0 and midpoint < center:
            left.append(line)
        elif slope > 0 and midpoint > center:
            right.append(line)
    y_bottom = float(height - 1)
    y_top = round((height - 1) * roi_top)
    left_points = _fit_side(left, y_bottom=y_bottom, y_top=y_top, width=width, height=height)
    right_points = _fit_side(right, y_bottom=y_bottom, y_top=y_top, width=width, height=height)
    detected_sides = int(bool(left_points)) + int(bool(right_points))
    return LaneEstimate(left=left_points, right=right_points, confidence=detected_sides / 2)


class CannyRoiHoughAdapter(BaseAdapter):
    """Runnable classical lane detector; OpenCV is loaded only when requested."""

    name = "canny-roi-hough"

    def __init__(
        self,
        *,
        canny_low: int = 50,
        canny_high: int = 150,
        roi_top: float = 0.6,
        hough_threshold: int = 25,
        min_line_length: int = 20,
        max_line_gap: int = 30,
    ) -> None:
        super().__init__()
        if canny_low < 0 or canny_high <= canny_low:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high")
        if not 0.0 < roi_top < 1.0:
            raise ValueError("roi_top must be between 0 and 1")
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.roi_top = roi_top
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self._cv2: Any = None
        self._np: Any = None

    def _load(self) -> None:
        try:
            self._cv2 = importlib.import_module("cv2")
            self._np = importlib.import_module("numpy")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "CannyRoiHoughAdapter requires optional dependencies; install "
                "'opencv-python' and 'numpy' (or use envs/lane.yml)."
            ) from exc

    def _predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        if not hasattr(frame, "shape") or len(frame.shape) not in (2, 3):
            raise TypeError("frame must be a grayscale or BGR image array")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        start = perf_counter()
        gray = frame if len(frame.shape) == 2 else self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        blurred = self._cv2.GaussianBlur(gray, (5, 5), 0)
        edges = self._cv2.Canny(blurred, self.canny_low, self.canny_high)
        mask = self._np.zeros_like(edges)
        top_y = int(round((height - 1) * self.roi_top))
        vertices = self._np.array(
            [[(0, height - 1), (int(width * 0.42), top_y), (int(width * 0.58), top_y), (width - 1, height - 1)]],
            dtype=self._np.int32,
        )
        self._cv2.fillPoly(mask, vertices, 255)
        roi_edges = self._cv2.bitwise_and(edges, mask)
        preprocess_ms = (perf_counter() - start) * 1000

        inference_start = perf_counter()
        segments = self._cv2.HoughLinesP(
            roi_edges,
            1,
            self._np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )
        inference_ms = (perf_counter() - inference_start) * 1000

        postprocess_start = perf_counter()
        lanes = segments_to_lane_estimate(segments, width=width, height=height, roi_top=self.roi_top)
        postprocess_ms = (perf_counter() - postprocess_start) * 1000
        return FrameRecord(
            frame_id=frame_id,
            timestamp_seconds=timestamp_seconds,
            lanes=lanes,
            timing=Timing(preprocess_ms, inference_ms, postprocess_ms),
        )

    def _evaluate(self, records: Sequence[FrameRecord]) -> dict[str, Any]:
        raise RuntimeError("Use CULaneOfficialEvaluator for benchmark metrics; no proxy metric is calculated.")

    def _close(self) -> None:
        self._cv2 = None
        self._np = None
