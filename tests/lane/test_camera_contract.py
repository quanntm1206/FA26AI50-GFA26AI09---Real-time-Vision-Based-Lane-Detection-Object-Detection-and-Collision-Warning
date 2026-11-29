import pytest

from adas_baselines.lane.camera_contract import CameraFrameContract, CameraContractError


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_camera_contract_round_trips_original_coordinates(rotation: int) -> None:
    contract = CameraFrameContract(
        camera_id="a73-back",
        source_width=1920,
        source_height=1080,
        crop_left=120,
        crop_top=40,
        crop_right=1800,
        crop_bottom=1040,
        rotation_degrees=rotation,
        stabilization_mode="OFF",
        timestamp_source="SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME",
        model_width=800,
        model_height=320,
    )
    points = ((120.0, 40.0), (960.0, 540.0), (1799.0, 1039.0))

    model_points = contract.original_to_model(points)
    restored = contract.model_to_original(model_points)

    for expected, observed in zip(points, restored, strict=True):
        assert observed == pytest.approx(expected, abs=1e-6)


def test_camera_contract_rejects_points_outside_bound_crop() -> None:
    contract = CameraFrameContract(
        camera_id="a73-back",
        source_width=1280,
        source_height=720,
        crop_left=10,
        crop_top=20,
        crop_right=1270,
        crop_bottom=700,
        rotation_degrees=0,
        stabilization_mode="OFF",
        timestamp_source="REALTIME",
        model_width=640,
        model_height=360,
    )

    with pytest.raises(CameraContractError, match="outside the bound crop"):
        contract.original_to_model(((0.0, 0.0),))


def test_camera_contract_hash_changes_when_crop_or_stabilization_changes() -> None:
    base = CameraFrameContract(
        camera_id="a73-back",
        source_width=1280,
        source_height=720,
        crop_left=0,
        crop_top=0,
        crop_right=1280,
        crop_bottom=720,
        rotation_degrees=0,
        stabilization_mode="OFF",
        timestamp_source="REALTIME",
        model_width=800,
        model_height=320,
    )
    cropped = CameraFrameContract(**{**base.to_dict(), "crop_left": 1})
    stabilized = CameraFrameContract(**{**base.to_dict(), "stabilization_mode": "ON"})

    assert base.sha256() != cropped.sha256()
    assert base.sha256() != stabilized.sha256()
