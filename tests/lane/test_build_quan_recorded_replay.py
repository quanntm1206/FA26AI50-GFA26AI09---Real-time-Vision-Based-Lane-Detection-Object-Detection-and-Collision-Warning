import hashlib
import json
from pathlib import Path

from scripts import build_quan_recorded_replay


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_fixture_uses_consecutive_validation_frames_and_hashed_predictions(tmp_path: Path) -> None:
    culane = tmp_path / "CULane"
    predictions = tmp_path / "predictions"
    records = ["/seq/0001.jpg", "/seq/0002.jpg", "/other/0001.jpg"]
    split_list = tmp_path / "val_images.txt"
    split_list.write_text("\n".join(records) + "\n", encoding="utf-8")
    for record in records:
        image = culane / record.lstrip("/")
        prediction = predictions / Path(record.lstrip("/")).with_suffix(".lines.txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        prediction.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(record.encode("ascii"))
        prediction.write_text(
            "30 30 28 40 26 48\n70 30 72 40 74 48\n",
            encoding="utf-8",
        )
    profile = tmp_path / "projection.json"
    profile.write_text(
        json.dumps(
            {
                "schema": "quan-recorded-replay-projection-v1",
                "kind": "software_fixture",
                "camera_id": "culane-software",
                "image_width": 100,
                "image_height": 50,
                "fx": 100.0,
                "fy": 100.0,
                "cx": 50.0,
                "cy": 20.0,
                "distortion_coefficients": [],
                "camera_height_m": 1.5,
                "camera_pitch_deg": 0.0,
                "camera_yaw_deg": 0.0,
                "camera_roll_deg": 0.0,
                "camera_offset_from_vehicle_center_m": 0.0,
                "calibration_method": "software_flat_ground_fixture",
                "calibration_error": 0.0,
            }
        ),
        encoding="utf-8",
    )
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            {
                "schema": "quan-lane-onnx-culane-validation-v1",
                "status": "pass",
                "selection_split": "validation",
                "test_used_for_selection": False,
                "model_id": "clrnet-r18",
                "run_id": "clrnet_confirm_seed17",
                "onnx_sha256": "d" * 64,
                "predictions_root": str(predictions),
                "split_list": str(split_list),
            }
        ),
        encoding="utf-8",
    )

    fixture = build_quan_recorded_replay.build_fixture(
        validation_report=validation,
        culane_root=culane,
        projection_profile=profile,
        max_frames=2,
    )

    assert fixture["evidence_domain"] == "recorded_replay"
    assert [frame["frame_id"] for frame in fixture["frames"]] == ["seq/0001", "seq/0002"]
    assert fixture["provenance"]["source_frames"][0]["sha256"] == _sha(culane / "seq/0001.jpg")
    assert fixture["provenance"]["lane_predictions"][0]["sha256"] == _sha(
        predictions / "seq/0001.lines.txt"
    )
    assert fixture["provenance"]["projection_profile"]["kind"] == "software_fixture"
    assert len(fixture["frames"][0]["left_boundary_ground_points_m"]) >= 2
    assert len(fixture["frames"][0]["right_boundary_ground_points_m"]) >= 2
