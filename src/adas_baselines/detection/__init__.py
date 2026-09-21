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
from .p121 import (
    P121ConfigError,
    build_p121_preflight,
    load_p121_config,
    run_p121_training,
    validate_p121_config,
)

__all__ = [
    "BDD100K_CLASSES",
    "ConversionResult",
    "DetectionConfigError",
    "ExternalDependencyError",
    "LocalWeightsError",
    "P121ConfigError",
    "ULTRALYTICS_CHECKPOINTS",
    "UltralyticsByteTrackAdapter",
    "UltralyticsDetectorAdapter",
    "build_p121_preflight",
    "convert_bdd100k_json",
    "load_detection_config",
    "load_p121_config",
    "run_p121_training",
    "validate_detection_config",
    "validate_p121_config",
]
