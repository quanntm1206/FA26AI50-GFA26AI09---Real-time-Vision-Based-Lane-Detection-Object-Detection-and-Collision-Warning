from pathlib import Path

import pytest

from adas_baselines.detection.external import (
    ExternalDependencyError,
    LocalWeightsError,
    ULTRALYTICS_CHECKPOINTS,
    UltralyticsByteTrackAdapter,
    UltralyticsDetectorAdapter,
)


class _Vector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Boxes:
    xyxy = _Vector([[1, 2, 11, 22]])
    conf = _Vector([0.75])
    cls = _Vector([2])
    id = _Vector([7])


class _Result:
    boxes = _Boxes()
    names = {2: "car"}


class _FakeModel:
    def predict(self, **kwargs):
        assert kwargs["verbose"] is False
        return [_Result()]

    def track(self, **kwargs):
        assert kwargs["tracker"] == "bytetrack.yaml"
        assert kwargs["persist"] is True
        return [_Result()]


def test_supported_ultralytics_checkpoints_include_plan_name_mapping() -> None:
    assert ULTRALYTICS_CHECKPOINTS == {
        "YOLOv10n": "yolov10n.pt",
        "YOLOv10s": "yolov10s.pt",
        "YOLOv10m": "yolov10m.pt",
    }


def test_detector_requires_existing_local_weights(tmp_path: Path) -> None:
    with pytest.raises(LocalWeightsError):
        UltralyticsDetectorAdapter(tmp_path / "missing.pt", model_factory=lambda _: _FakeModel()).load()


@pytest.mark.parametrize("kwargs", [{"imgsz": 0}, {"confidence": -0.1}, {"confidence": 1.1}])
def test_detector_validates_inference_settings(tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        UltralyticsDetectorAdapter(tmp_path / "weights.pt", **kwargs)


def test_detector_normalizes_ultralytics_results_without_importing_ultralytics(tmp_path: Path) -> None:
    weights = tmp_path / "yolov10n.pt"
    weights.write_bytes(b"local")
    adapter = UltralyticsDetectorAdapter(weights, model_factory=lambda _: _FakeModel())
    adapter.load()
    record = adapter.predict(object(), frame_id="f1", timestamp_seconds=0.25)
    adapter.close()
    assert len(record.detections) == 1
    assert record.detections[0].label == "car"
    assert record.detections[0].confidence == 0.75
    assert record.detections[0].class_id == 2
    assert record.detections[0].track_id is None


def test_bytetrack_normalizes_track_id(tmp_path: Path) -> None:
    weights = tmp_path / "yolo11s.pt"
    weights.write_bytes(b"local")
    adapter = UltralyticsByteTrackAdapter(weights, model_factory=lambda _: _FakeModel())
    adapter.load()
    tracks = adapter.track(object(), frame_id="f1", timestamp_seconds=0.25)
    adapter.close()
    assert [(track.track_id, track.label, track.confidence, track.class_id) for track in tracks] == [("7", "car", 0.75, 2)]


def test_missing_optional_dependency_has_actionable_error(tmp_path: Path, monkeypatch) -> None:
    weights = tmp_path / "yolov10s.pt"
    weights.write_bytes(b"local")
    monkeypatch.setattr("adas_baselines.detection.external.import_module", lambda _: (_ for _ in ()).throw(ImportError()))
    with pytest.raises(ExternalDependencyError, match="ultralytics"):
        UltralyticsDetectorAdapter(weights).load()
