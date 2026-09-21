import json
from pathlib import Path

import pytest

from adas_baselines.lane.carla_intrusion import (
    CarlaLaneIntrusionFrame,
    CarlaLaneIntrusionProtocolError,
    build_oracle_intrusion,
    load_carla_intrusion_protocol,
)
from adas_baselines.lane.intrusion import VehicleProfile


ROOT = Path(__file__).resolve().parents[2]


def test_repository_carla_protocol_contains_required_offsets_modes_and_scenarios() -> None:
    protocol = load_carla_intrusion_protocol(ROOT / "configs/lane/legal_intrusion_carla.yaml")
    assert protocol["offsets_cm"] == [-50, -30, -20, -10, -5, 0, 5, 10, 20, 30, 50]
    assert protocol["modes"] == ["oracle", "predicted"]
    assert {scenario["lane_case"] for scenario in protocol["scenarios"]} >= {
        "white_solid",
        "white_dashed",
        "yellow_solid",
        "double_yellow_ego_dashed",
        "double_yellow_ego_solid",
    }


def test_oracle_frame_builds_signed_intrusion_from_world_geometry() -> None:
    frame = CarlaLaneIntrusionFrame(
        frame_id="0001",
        timestamp_seconds=0.05,
        boundary_group_id="left-1",
        side="left",
        lane_boundary_vehicle_points_m=((1.0, 0.8, 0.0), (5.0, 0.8, 0.0)),
        ego_footprint_vehicle_m=((2.0, 0.9), (2.0, -0.9), (-2.0, -0.9), (-2.0, 0.9)),
        camera_calibration={"camera_id": "carla-front"},
        scenario_metadata={"lane_case": "yellow_solid", "offset_cm": 10},
    )
    vehicle = VehicleProfile("carla-ego", 1.8, 4.0, 0.0, 1.0, frame.ego_footprint_vehicle_m)
    estimate = build_oracle_intrusion(frame, vehicle)
    assert estimate.signed_intrusion_m == pytest.approx(0.1)
    assert estimate.method == "calibrated_ipm"
    assert estimate.calibration_id == "carla-front"


def test_protocol_rejects_missing_predicted_mode(tmp_path: Path) -> None:
    path = tmp_path / "protocol.json"
    path.write_text(
        json.dumps(
            {
                "protocol_version": "1.0",
                "offsets_cm": [-5, 0, 5],
                "modes": ["oracle"],
                "scenarios": [{"id": "s1", "lane_case": "white_solid", "geometry": "straight", "surface": "flat", "weather": "day"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CarlaLaneIntrusionProtocolError, match="oracle and predicted"):
        load_carla_intrusion_protocol(path)
