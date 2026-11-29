"""TDD contract for the bounded, qualitative-only Lane video demo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from adas_baselines.lane.demo_video import (
    VideoLimits,
    audit_demo_run,
    classify_input_domain,
    decode_ufld_logits,
    process_video,
    probe_video,
    qualitative_record,
    sample_stride,
    verify_model_manifest,
)


def _video(path: Path, *, frames: int = 10, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (160, 90))
    assert writer.isOpened()
    for index in range(frames):
        image = np.full((90, 160, 3), 30 + index, dtype=np.uint8)
        writer.write(image)
    writer.release()


def test_decoder_no_lane_and_original_geometry():
    logits = np.full((1, 201, 18, 4), -10.0, dtype=np.float32)
    logits[:, 200] = 10.0
    assert decode_ufld_logits(logits, width=320, height=180) == []
    logits[:, 200, :3, 0] = -10.0
    logits[:, 100, :3, 0] = 10.0
    lanes = decode_ufld_logits(logits, width=320, height=180)
    assert len(lanes) == 1
    assert lanes[0].shape == (3, 2)
    assert np.isfinite(lanes[0]).all()
    assert np.all((lanes[0][:, 0] >= 0) & (lanes[0][:, 0] < 320))
    assert np.all((lanes[0][:, 1] >= 0) & (lanes[0][:, 1] < 180))


def test_decoder_rejects_bad_shape_and_coordinates():
    with pytest.raises(ValueError):
        decode_ufld_logits(np.zeros((1, 10), dtype=np.float32), width=320, height=180)
    with pytest.raises(ValueError):
        decode_ufld_logits(np.full((1, 201, 18, 4), np.nan, dtype=np.float32),
                           width=320, height=180)


def test_record_never_claims_footprint_or_legal_warning():
    empty = qualitative_record([], frame_id="demo-0", timestamp_ns=0,
                               width=320, height=180)
    assert empty.lanes is None
    assert empty.lane_position.state == "UNKNOWN"
    assert empty.lane_position.center_offset_m is None
    assert empty.lane_alert.intrusion_cm is None
    assert empty.lane_alert.legal_severity == "none"
    assert empty.lane_alert.audio_allowed is False
    assert empty.lane_alert.haptic_allowed is False
    assert "NO_LANE_OBSERVED" in empty.lane_position.reason_codes
    lane = np.array([[20., 170.], [22., 150.], [25., 130.]])
    seen = qualitative_record([lane], frame_id="demo-1", timestamp_ns=1,
                              width=320, height=180)
    assert seen.lane_position.state == "UNKNOWN"
    assert seen.lane_alert.legal_severity == "none"
    assert len(seen.lanes.polylines) == 1
    assert seen.lanes.polylines[0].role == "other"
    assert seen.lanes.polylines[0].confidence == 0.0


def test_video_probe_rejects_missing_empty_and_unsupported(tmp_path: Path):
    limits = VideoLimits(max_bytes=1_000_000)
    with pytest.raises(ValueError):
        probe_video(tmp_path / "missing.mp4", limits)
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        probe_video(empty, limits)
    wrong = tmp_path / "clip.txt"
    wrong.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        probe_video(wrong, limits)


def test_stride_and_video_limits(tmp_path: Path):
    assert sample_stride(10.0, 5.0) == 2
    assert sample_stride(4.0, 5.0) == 1
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=10)
    info = probe_video(clip, VideoLimits(max_bytes=1_000_000,
                                         max_duration_s=2.0))
    assert info.frame_count == 10
    assert info.width == 160 and info.height == 90
    with pytest.raises(ValueError):
        probe_video(clip, VideoLimits(max_bytes=10))
    with pytest.raises(ValueError):
        probe_video(clip, VideoLimits(max_bytes=1_000_000,
                                      max_duration_s=0.5))


def test_model_manifest_verifies_hash_and_rejects_traversal(tmp_path: Path):
    assets = tmp_path / "assets"
    models = assets / "models"
    models.mkdir(parents=True)
    model = models / "lane_detector.onnx"
    model.write_bytes(b"frozen-model-fixture")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest = models / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0",
                                    "models": {"lane": {"model_type": "ufld-r18",
                                                        "path": "models/lane_detector.onnx",
                                                        "sha256": digest}}}))
    assert verify_model_manifest(manifest) == (model, digest)
    manifest.write_text(manifest.read_text().replace(digest, "0"*64))
    with pytest.raises(ValueError):
        verify_model_manifest(manifest)
    manifest.write_text(json.dumps({"protocol_version": "1.0",
                                    "models": {"lane": {"model_type": "ufld-r18",
                                                        "path": "../outside.onnx",
                                                        "sha256": digest}}}))
    with pytest.raises(ValueError):
        verify_model_manifest(manifest)


def test_processor_samples_without_stale_reuse_and_writes_contract(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=10)
    calls = []

    class FakePredictor:
        def infer(self, frame):
            calls.append(int(frame[0, 0, 0]))
            if len(calls) % 2:
                return [], {"preprocess_ms": 1.0, "inference_ms": 2.0,
                            "postprocess_ms": 1.0}
            return [np.array([[20., 80.], [22., 65.], [24., 50.]])], {
                "preprocess_ms": 1.0, "inference_ms": 2.0,
                "postprocess_ms": 1.0}

    output = tmp_path / "run"
    report = process_video(clip, output, predictor=FakePredictor(),
                           model_sha256="a"*64,
                           limits=VideoLimits(max_bytes=1_000_000,
                                               max_duration_s=2.0,
                                               target_fps=5.0))
    assert report["status"] == "complete"
    assert report["processed_frames"] == 5
    assert report["schema"] == "quan-lane-demo-v2"
    assert report["lane_observation"] == {
        "frames_with_lane_geometry": 2,
        "frames_without_lane_geometry": 3,
        "fraction_with_lane_geometry": 0.4,
        "claim_scope": "model_output_presence_not_accuracy",
    }
    assert len(report["processor_sha256"]) == 64
    assert report["environment"]["python"]
    assert report["environment"]["opencv"]
    assert len(calls) == 5
    rows = [json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines()]
    assert len(rows) == 5
    assert [r["source_frame_index"] for r in rows] == [0, 2, 4, 6, 8]
    assert all(r["frame_record"]["lane_position"]["state"] == "UNKNOWN" for r in rows)
    assert all(r["frame_record"]["lane_alert"]["audio_allowed"] is False for r in rows)
    assert rows[0]["pixel_lanes"] == []
    assert len(rows[1]["pixel_lanes"]) == 1
    assert (output / "annotated.mp4").is_file()
    assert (output / "annotated.webm").is_file()
    preview = cv2.VideoCapture(str(output / "annotated.webm"))
    assert preview.isOpened()
    assert int(preview.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    preview.release()


def test_processor_keeps_incomplete_artifact_on_inference_error(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=5)

    class BrokenPredictor:
        def infer(self, frame):
            raise RuntimeError("model failure")

    output = tmp_path / "broken"
    with pytest.raises(RuntimeError):
        process_video(clip, output, predictor=BrokenPredictor(),
                      model_sha256="a"*64,
                      limits=VideoLimits(max_bytes=1_000_000,
                                          max_duration_s=2.0))
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"


def test_processor_rejects_silent_video_writer_failure(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyWriter:
        def isOpened(self):
            return True

        def write(self, frame):
            pass

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: EmptyWriter())

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "silent"
    with pytest.raises(RuntimeError, match="annotated video"):
        process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"


def test_audit_detects_posthoc_record_and_video_drift(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=4)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert audit_demo_run(output)["status"] == "complete"
    rows = (output / "frames.jsonl").read_text()
    (output / "frames.jsonl").write_text(rows.replace('"UNKNOWN"', '"CENTERED"', 1))
    report = audit_demo_run(output)
    assert report["status"] == "incomplete"
    assert "HASH_MISMATCH" in report["reason_codes"]


def test_audit_recomputes_lane_observation_counts(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=4)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["lane_observation"]["frames_with_lane_geometry"] == 0
    assert manifest["lane_observation"]["frames_without_lane_geometry"] == 2
    manifest["lane_observation"]["frames_with_lane_geometry"] = 2
    manifest["lane_observation"]["frames_without_lane_geometry"] = 0
    manifest["lane_observation"]["fraction_with_lane_geometry"] = 1.0
    manifest_path.write_text(json.dumps(manifest))
    assert "OBSERVATION_COUNT_MISMATCH" in audit_demo_run(output)["reason_codes"]


def test_audit_keeps_pre_observation_v1_runs_readable(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema"] = "quan-lane-demo-v1"
    del manifest["lane_observation"]
    manifest_path.write_text(json.dumps(manifest))
    assert audit_demo_run(output)["status"] == "complete"


def test_audit_rejects_numeric_intrusion_even_with_rehashed_artifact(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    path = output / "frames.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["frame_record"]["lane_position"]["lane_width_m"] = 3.5
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    manifest = output / "run_manifest.json"
    payload = json.loads(manifest.read_text())
    payload["artifacts"]["frames.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload))
    report = audit_demo_run(output)
    assert report["status"] == "incomplete"
    assert "UNSAFE_CONTRACT_CLAIM" in report["reason_codes"]


def test_processor_does_not_report_complete_when_final_audit_fails(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    import adas_baselines.lane.demo_video as demo
    monkeypatch.setattr(demo, "audit_demo_run",
                        lambda path: {"status": "incomplete", "reason_codes": ["FIXTURE_FAILURE"]})
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="audit"):
        process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"


def test_audit_handles_corrupt_source_metadata_without_crashing(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    manifest = output / "run_manifest.json"
    payload = json.loads(manifest.read_text())
    payload["source"]["fps"] = 0
    manifest.write_text(json.dumps(payload))
    assert audit_demo_run(output)["status"] == "incomplete"


def test_audit_handles_wrong_manifest_type(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text("[]")
    assert audit_demo_run(run)["status"] == "incomplete"


def test_input_domain_classification_is_explicit_not_accuracy_claim():
    assert classify_input_domain(1640, 590) == ("CULANE_ASPECT_COMPATIBLE", ())
    assert classify_input_domain(1920, 540)[0] == "ASPECT_SHIFT_UNVALIDATED"
    assert classify_input_domain(720, 720)[0] == "ASPECT_SHIFT_UNVALIDATED"
    assert classify_input_domain(590, 1640)[0] == "PORTRAIT_UNSUPPORTED"
    with pytest.raises(ValueError):
        classify_input_domain(0, 590)


def test_portrait_video_is_rejected_before_inference(tmp_path: Path):
    portrait = tmp_path / "portrait.mp4"
    writer = cv2.VideoWriter(str(portrait), cv2.VideoWriter_fourcc(*"mp4v"), 10, (90, 160))
    assert writer.isOpened()
    writer.write(np.zeros((160, 90, 3), np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="portrait"):
        probe_video(portrait)


def test_metadata_records_aspect_shift_without_claiming_validated_domain(tmp_path: Path):
    wide = tmp_path / "wide.mp4"
    writer = cv2.VideoWriter(str(wide), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 90))
    assert writer.isOpened()
    writer.write(np.zeros((90, 320, 3), np.uint8))
    writer.release()

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    report = process_video(wide, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert report["input_domain"]["status"] == "ASPECT_SHIFT_UNVALIDATED"
    assert "ASPECT_RATIO_SHIFT_FROM_CULANE" in report["input_domain"]["reason_codes"]


def test_audit_rejects_unsafe_input_domain_metadata(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    manifest = output / "run_manifest.json"
    payload = json.loads(manifest.read_text())
    payload["input_domain"]["status"] = "VALIDATED_REAL_ROAD"
    manifest.write_text(json.dumps(payload))
    report = audit_demo_run(output)
    assert report["status"] == "incomplete"
    assert "DOMAIN_METADATA_INVALID" in report["reason_codes"]


def test_audit_rejects_warning_flag_or_missing_fail_closed_reasons(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    manifest = output / "run_manifest.json"
    payload = json.loads(manifest.read_text())
    payload["warnings_enabled"] = True
    manifest.write_text(json.dumps(payload))
    assert "UNSAFE_MANIFEST_CLAIM" in audit_demo_run(output)["reason_codes"]
    payload["warnings_enabled"] = False
    manifest.write_text(json.dumps(payload))
    records = output / "frames.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    rows[0]["frame_record"]["lane_position"]["reason_codes"] = []
    records.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    payload["artifacts"]["frames.jsonl"] = hashlib.sha256(records.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload))
    assert "UNSAFE_CONTRACT_CLAIM" in audit_demo_run(output)["reason_codes"]


def test_processor_rejects_underreported_frame_count(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=4)
    original = cv2.VideoCapture

    class UnderreportedCapture:
        def __init__(self, path):
            self.inner = original(path)

        def isOpened(self):
            return self.inner.isOpened()

        def get(self, property_id):
            value = self.inner.get(property_id)
            return value - 1 if property_id == cv2.CAP_PROP_FRAME_COUNT else value

        def read(self):
            return self.inner.read()

        def release(self):
            self.inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", UnderreportedCapture)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="source frame count"):
        process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"


def test_probe_rejects_nonzero_orientation_metadata(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)
    original = cv2.VideoCapture

    class RotatedCapture:
        def __init__(self, path):
            self.inner = original(path)

        def isOpened(self):
            return self.inner.isOpened()

        def get(self, property_id):
            if property_id == cv2.CAP_PROP_ORIENTATION_META:
                return 180.0
            return self.inner.get(property_id)

        def read(self):
            return self.inner.read()

        def release(self):
            self.inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", RotatedCapture)
    with pytest.raises(ValueError, match="orientation"):
        probe_video(clip)


def test_processor_rejects_nonuniform_source_timestamps(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=4, fps=10.0)
    original = cv2.VideoCapture

    class VariableTimestampCapture:
        def __init__(self, path):
            self.inner = original(path)
            self.read_count = 0

        def isOpened(self):
            return self.inner.isOpened()

        def get(self, property_id):
            if property_id == cv2.CAP_PROP_POS_MSEC and self.read_count >= 3:
                return 350.0
            return self.inner.get(property_id)

        def read(self):
            result = self.inner.read()
            if result[0]:
                self.read_count += 1
            return result

        def release(self):
            self.inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", VariableTimestampCapture)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    with pytest.raises(ValueError, match="variable-frame-rate"):
        process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"


def test_processor_marks_midstream_decode_failure_incomplete(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=4)
    original = cv2.VideoCapture

    class BrokenCapture:
        def __init__(self, path):
            self.inner = original(path)
            self.read_count = 0

        def isOpened(self):
            return self.inner.isOpened()

        def get(self, property_id):
            return self.inner.get(property_id)

        def read(self):
            self.read_count += 1
            return (False, None) if self.read_count == 3 else self.inner.read()

        def release(self):
            self.inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", BrokenCapture)

    class EmptyPredictor:
        def infer(self, frame):
            return [], {}

    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="decode failed"):
        process_video(clip, output, predictor=EmptyPredictor(), model_sha256="a" * 64)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"
