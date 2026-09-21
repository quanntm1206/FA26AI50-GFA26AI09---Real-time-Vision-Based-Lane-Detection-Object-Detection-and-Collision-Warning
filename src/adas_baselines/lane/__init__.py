"""Lane-detection baselines and CULane integration helpers."""

from .canny_hough import CannyRoiHoughAdapter, segments_to_lane_estimate
from .carla_intrusion import (
    CarlaLaneIntrusionFrame,
    CarlaLaneIntrusionProtocolError,
    build_oracle_intrusion,
    load_carla_intrusion_protocol,
)
from .culane import (
    CULANE_OFFICIAL_TEST_SPLITS,
    CULaneEvaluationReport,
    CULaneEvaluatorResult,
    CULaneManifest,
    CULaneOfficialEvaluator,
    CULaneParseError,
    CULaneSample,
    parse_culane_evaluator_output,
)
from .external import (
    CLRNetAdapter,
    LaneATTAdapter,
    RESAAdapter,
    UFLDAdapter,
    ExternalLaneAdapter,
    ExternalLaneConfig,
    ExternalLaneConfigError,
    load_external_lane_config,
)
from .intrusion import (
    CameraProfile,
    LaneIntrusionError,
    LaneIntrusionEstimate,
    VehicleProfile,
    compute_intrusion_metrics,
    estimate_ground_intrusion,
    project_image_points_to_ground,
)
from .legal import (
    BoundaryGroup,
    LaneLegalFrame,
    LaneLegalValidationError,
    LaneMarking,
    LegalDecision,
    classify_lane_warning,
    derive_legal_decision,
)
from .lstr import (
    LSTR_OFFICIAL_REPOSITORY,
    LSTR_OFFICIAL_REVISION,
    LSTR_PAPER_URL,
    build_lstr_culane_config,
    discover_latest_lstr_checkpoint,
)

__all__ = [
    "CLRNetAdapter",
    "CULANE_OFFICIAL_TEST_SPLITS",
    "CULaneEvaluationReport",
    "CULaneEvaluatorResult",
    "CULaneManifest",
    "CULaneOfficialEvaluator",
    "CULaneParseError",
    "CULaneSample",
    "CannyRoiHoughAdapter",
    "CarlaLaneIntrusionFrame",
    "CarlaLaneIntrusionProtocolError",
    "CameraProfile",
    "ExternalLaneAdapter",
    "ExternalLaneConfig",
    "ExternalLaneConfigError",
    "LaneATTAdapter",
    "LaneIntrusionError",
    "LaneIntrusionEstimate",
    "LaneLegalFrame",
    "LaneLegalValidationError",
    "LaneMarking",
    "LegalDecision",
    "RESAAdapter",
    "UFLDAdapter",
    "VehicleProfile",
    "BoundaryGroup",
    "build_oracle_intrusion",
    "classify_lane_warning",
    "compute_intrusion_metrics",
    "derive_legal_decision",
    "estimate_ground_intrusion",
    "load_external_lane_config",
    "load_carla_intrusion_protocol",
    "parse_culane_evaluator_output",
    "project_image_points_to_ground",
    "segments_to_lane_estimate",
]
