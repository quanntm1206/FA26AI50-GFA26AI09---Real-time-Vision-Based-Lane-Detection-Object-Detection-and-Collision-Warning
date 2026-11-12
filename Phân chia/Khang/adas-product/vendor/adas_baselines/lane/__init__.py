# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/__init__.py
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
from .position import (
    LanePositionError,
    LaneWarningConfig,
    LaneWarningStateMachine,
    build_lane_alert,
    estimate_lane_position,
)
from .relation import (
    LaneRelationError,
    TrackFootprint,
    TrackLaneRelation,
    classify_track_lane_relation,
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
    "LanePositionError",
    "LaneRelationError",
    "LaneWarningConfig",
    "LaneWarningStateMachine",
    "LegalDecision",
    "RESAAdapter",
    "UFLDAdapter",
    "VehicleProfile",
    "TrackFootprint",
    "TrackLaneRelation",
    "BoundaryGroup",
    "build_oracle_intrusion",
    "build_lane_alert",
    "classify_lane_warning",
    "classify_track_lane_relation",
    "compute_intrusion_metrics",
    "derive_legal_decision",
    "estimate_ground_intrusion",
    "estimate_lane_position",
    "load_external_lane_config",
    "load_carla_intrusion_protocol",
    "parse_culane_evaluator_output",
    "project_image_points_to_ground",
    "segments_to_lane_estimate",
]
