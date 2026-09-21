"""Dependency-light object detection and tracking baseline scaffolding."""

from .bdd100k import BDD100K_CLASSES, ConversionResult, convert_bdd100k_json
from .config import DetectionConfigError, load_detection_config, validate_detection_config
from .external import (
    ExternalDependencyError,
    LocalWeightsError,
    ULTRALYTICS_CHECKPOINTS,
    UltralyticsByteTrackAdapter,
    UltralyticsDetectorAdapter,
)

__all__ = [
    "BDD100K_CLASSES",
    "ConversionResult",
    "DetectionConfigError",
    "ExternalDependencyError",
    "LocalWeightsError",
    "ULTRALYTICS_CHECKPOINTS",
    "UltralyticsByteTrackAdapter",
    "UltralyticsDetectorAdapter",
    "convert_bdd100k_json",
    "load_detection_config",
    "validate_detection_config",
]
