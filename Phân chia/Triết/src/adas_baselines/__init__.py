"""Shared contracts and utilities for ADAS baseline implementations."""

from .adapters import BaseAdapter
from .pipeline import IntegratedPipeline, merge_frame_records
from .contracts import (
    CONTRACT_VERSION,
    BBox,
    DepthArtifact,
    Detection,
    ExperimentContext,
    FrameRecord,
    LaneEstimate,
    LanePoint,
    LanePolyline,
    RiskAssessment,
    RunManifest,
    Timing,
    ValidationError,
)

__all__ = [
    "CONTRACT_VERSION",
    "BBox",
    "BaseAdapter",
    "DepthArtifact",
    "Detection",
    "ExperimentContext",
    "FrameRecord",
    "IntegratedPipeline",
    "LaneEstimate",
    "LanePoint",
    "LanePolyline",
    "RiskAssessment",
    "RunManifest",
    "Timing",
    "ValidationError",
    "merge_frame_records",
]
