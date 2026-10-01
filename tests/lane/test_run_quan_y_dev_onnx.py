import pytest

from scripts.run_quan_y_dev_onnx import validate_capture_scope


def test_y_development_scope_rejects_wrong_route_or_frame_count():
    source = {"map": "Town04_Opt", "road_id": 5, "frames": 30}
    capture = {"status": "CAPTURE_COMPLETE", "map": "Carla/Maps/Town04_Opt",
               "route": {"road_id": 5}, "frame_count": 30}
    validate_capture_scope(capture, source)
    with pytest.raises(ValueError):
        validate_capture_scope({**capture, "frame_count": 29}, source)
    with pytest.raises(ValueError):
        validate_capture_scope({**capture, "route": {"road_id": 19}}, source)
