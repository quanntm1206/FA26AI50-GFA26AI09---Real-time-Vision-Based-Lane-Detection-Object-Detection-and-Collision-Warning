"""Local upload UI security and fail-closed lifecycle tests."""

from __future__ import annotations

from io import BytesIO
import json
import hashlib
from pathlib import Path
import re
from threading import Event
import time
from collections import namedtuple

import cv2
import numpy as np

from adas_baselines.lane.demo_video import VideoLimits
from adas_baselines.lane.demo_web import create_app


def _video_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 90))
    assert writer.isOpened()
    for index in range(4):
        writer.write(np.full((90, 160, 3), 40 + index, np.uint8))
    writer.release()
    return path.read_bytes()


class FakePredictor:
    def infer(self, frame):
        return [], {"preprocess_ms": 0.1, "inference_ms": 0.2, "postprocess_ms": 0.1}


def _client(tmp_path: Path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture-model")
    app = create_app(artifact_root=tmp_path / "artifacts", model_path=model,
                     model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                     predictor_factory=lambda _: FakePredictor(),
                     synchronous=True)
    return app.test_client()


def _token(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "LANE LOOKAHEAD" in html
    assert "UNVERIFIED" in html
    assert 'data-max-bytes="' in html
    assert 'id="recent-runs"' in html
    match = re.search(r'<meta name="demo-token" content="([0-9a-f]+)"', html)
    assert match
    return match.group(1)


def test_rejects_bad_token_and_invalid_upload(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    assert client.post("/api/jobs", data={"video": (BytesIO(b"bad"), "clip.mp4")}).status_code == 403
    headers = {"X-Demo-Token": token}
    assert client.post("/api/jobs", data={}, headers=headers).status_code == 400
    assert client.post("/api/jobs", data={"video": (BytesIO(b"bad"), "clip.txt")},
                       headers=headers).status_code == 400
    assert client.post("/api/jobs", data={"video": (BytesIO(b"bad"), "clip.mp4")},
                       headers=headers).status_code == 400
    assert client.get("/api/jobs/../../etc/passwd").status_code in {404, 308}


def test_completed_job_guarded_downloads_and_contract(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    response = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "../clip.mp4")},
                           headers={"X-Demo-Token": token})
    assert response.status_code == 202
    job_id = response.json["job_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", job_id)
    status = client.get(f"/api/jobs/{job_id}")
    assert status.json["status"] == "complete"
    assert status.json["processed_frames"] == 2
    assert status.json["lane_observation"]["frames_with_lane_geometry"] == 0
    assert status.json["lane_observation"]["frames_without_lane_geometry"] == 2
    assert status.json["lane_observation"]["fraction_with_lane_geometry"] == 0.0
    assert "input_domain" in status.json
    assert "source_sha256" in status.json and "model_sha256" in status.json
    manifest = client.get(f"/api/jobs/{job_id}/manifest")
    assert manifest.status_code == 200
    assert json.loads(manifest.data)["status"] == "complete"
    assert client.get(f"/api/jobs/{job_id}/video").status_code == 200
    preview = client.get(f"/api/jobs/{job_id}/preview")
    assert preview.status_code == 200
    assert preview.mimetype == "video/webm"
    assert client.get("/api/jobs/" + "0" * 32 + "/video").status_code == 404
    assert not (tmp_path / "clip.mp4").exists()


def test_failed_job_never_exposes_partial_video(tmp_path: Path):
    class BrokenPredictor:
        def infer(self, frame):
            raise RuntimeError("failed inference")

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture-model")
    app = create_app(artifact_root=tmp_path / "artifacts", model_path=model,
                     model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                     synchronous=True)
    client = app.test_client()
    token = _token(client)
    response = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                           headers={"X-Demo-Token": token})
    job_id = response.json["job_id"]
    assert client.get(f"/api/jobs/{job_id}").json["status"] == "incomplete"
    assert client.get(f"/api/jobs/{job_id}/video").status_code == 409
    assert client.get(f"/api/jobs/{job_id}/preview").status_code == 409


def test_model_hash_drift_fails_closed(tmp_path: Path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"first")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    app = create_app(artifact_root=tmp_path / "artifacts", model_path=model,
                     model_sha256=digest, predictor_factory=lambda _: FakePredictor(),
                     synchronous=True)
    client = app.test_client()
    token = _token(client)
    model.write_bytes(b"changed")
    response = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                           headers={"X-Demo-Token": token})
    job_id = response.json["job_id"]
    assert client.get(f"/api/jobs/{job_id}").json["status"] == "incomplete"
    assert client.get(f"/api/jobs/{job_id}/video").status_code == 409


def test_completed_job_turns_incomplete_if_artifact_changes(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    response = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                           headers={"X-Demo-Token": token})
    job_id = response.json["job_id"]
    artifact = tmp_path / "artifacts" / "runs" / job_id / "annotated.webm"
    artifact.write_bytes(artifact.read_bytes() + b"drift")
    assert client.get(f"/api/jobs/{job_id}").json["status"] == "incomplete"
    assert client.get(f"/api/jobs/{job_id}/preview").status_code == 409
    assert client.get(f"/api/jobs/{job_id}/video").status_code == 409


def test_oversized_upload_rejected_without_stale_busy_lock(tmp_path: Path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture-model")
    app = create_app(artifact_root=tmp_path / "artifacts", model_path=model,
                     model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                     predictor_factory=lambda _: FakePredictor(), synchronous=True,
                     limits=VideoLimits(max_bytes=100))
    client = app.test_client()
    token = _token(client)
    payload = _video_bytes(tmp_path)
    for _ in range(2):
        result = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                             headers={"X-Demo-Token": token})
        assert result.status_code == 400
        assert result.json["error"] == "INVALID_VIDEO"


def test_second_job_is_rejected_while_first_is_running(tmp_path: Path):
    gate = Event()

    class SlowPredictor:
        def infer(self, frame):
            assert gate.wait(5)
            return [], {}

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture-model")
    app = create_app(artifact_root=tmp_path / "artifacts", model_path=model,
                     model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                     predictor_factory=lambda _: SlowPredictor(), synchronous=False)
    client = app.test_client()
    token = _token(client)
    payload = _video_bytes(tmp_path)
    first = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                        headers={"X-Demo-Token": token})
    assert first.status_code == 202
    second = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    assert second.status_code == 429
    gate.set()
    for _ in range(50):
        status = client.get(f"/api/jobs/{first.json['job_id']}").json["status"]
        if status != "processing":
            break
        time.sleep(0.02)
    assert status == "complete"


def test_restart_recovers_only_hash_audited_complete_jobs(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    result = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    job_id = result.json["job_id"]
    assert client.get(f"/api/jobs/{job_id}").json["status"] == "complete"
    fresh = _client(tmp_path)
    listing = fresh.get("/api/jobs")
    assert listing.status_code == 200
    assert any(row["job_id"] == job_id and row["status"] == "complete"
               for row in listing.json["jobs"])
    assert fresh.get(f"/api/jobs/{job_id}/preview").status_code == 200
    assert "source_sha256" in fresh.get(f"/api/jobs/{job_id}").json
    assert fresh.get(f"/api/jobs/{job_id}").json["lane_observation"]["frames_without_lane_geometry"] == 2


def test_restart_legacy_run_reports_observation_unavailable(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    result = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    job_id = result.json["job_id"]
    manifest_path = tmp_path / "artifacts" / "runs" / job_id / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema"] = "quan-lane-demo-v1"
    del manifest["lane_observation"]
    manifest_path.write_text(json.dumps(manifest))
    fresh = _client(tmp_path)
    job = fresh.get(f"/api/jobs/{job_id}").json
    assert job["status"] == "complete"
    assert job["lane_observation"]["frames_with_lane_geometry"] is None
    assert job["lane_observation"]["claim_scope"] == "not_recorded_legacy"


def test_restart_does_not_promote_tampered_or_partial_runs(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    result = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    job_id = result.json["job_id"]
    run = tmp_path / "artifacts" / "runs" / job_id
    (run / "frames.jsonl").write_text("tampered")
    partial_id = "f" * 32
    partial = tmp_path / "artifacts" / "runs" / partial_id
    partial.mkdir()
    (partial / "run_manifest.json").write_text(json.dumps({"status": "incomplete"}))
    fresh = _client(tmp_path)
    statuses = {row["job_id"]: row["status"] for row in fresh.get("/api/jobs").json["jobs"]}
    assert statuses[job_id] == "incomplete"
    assert statuses[partial_id] == "incomplete"
    assert fresh.get(f"/api/jobs/{job_id}/preview").status_code == 409
    assert fresh.get(f"/api/jobs/{partial_id}/video").status_code == 409


def test_restart_does_not_promote_run_if_model_hash_changed(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    result = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    job_id = result.json["job_id"]
    (tmp_path / "model.onnx").write_bytes(b"model changed after run")
    fresh = create_app(artifact_root=tmp_path / "artifacts", model_path=tmp_path / "model.onnx",
                       model_sha256=hashlib.sha256(b"fixture-model").hexdigest(),
                       predictor_factory=lambda _: FakePredictor(), synchronous=True).test_client()
    assert fresh.get(f"/api/jobs/{job_id}").json["status"] == "incomplete"
    assert fresh.get(f"/api/jobs/{job_id}/preview").status_code == 409


def test_disk_budget_rejects_upload_before_writing_artifact(tmp_path: Path, monkeypatch):
    client = _client(tmp_path)
    token = _token(client)
    import adas_baselines.lane.demo_web as demo_web
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(demo_web.shutil, "disk_usage", lambda _: Usage(1000, 900, 100))
    response = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                           headers={"X-Demo-Token": token})
    assert response.status_code == 507
    assert response.json["error"] == "DISK_SPACE_LOW"
    uploads = tmp_path / "artifacts" / "uploads"
    assert not uploads.exists() or not list(uploads.iterdir())


def test_upload_storage_error_releases_busy_lock(tmp_path: Path, monkeypatch):
    client = _client(tmp_path)
    token = _token(client)
    original = Path.mkdir

    def fail_upload_dir(path, *args, **kwargs):
        if path.parent.name == "uploads":
            raise OSError("fixture storage unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_upload_dir)
    payload = _video_bytes(tmp_path)
    for _ in range(2):
        result = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                             headers={"X-Demo-Token": token})
        assert result.status_code == 507
        assert result.json["error"] == "ARTIFACT_STORAGE_UNAVAILABLE"


def test_restart_does_not_promote_run_if_source_upload_changed(tmp_path: Path):
    client = _client(tmp_path)
    token = _token(client)
    result = client.post("/api/jobs", data={"video": (BytesIO(_video_bytes(tmp_path)), "clip.mp4")},
                         headers={"X-Demo-Token": token})
    job_id = result.json["job_id"]
    source = tmp_path / "artifacts" / "uploads" / job_id / "source.mp4"
    source.write_bytes(source.read_bytes() + b"tampered")
    fresh = _client(tmp_path)
    assert fresh.get(f"/api/jobs/{job_id}").json["status"] == "incomplete"
    assert fresh.get(f"/api/jobs/{job_id}/preview").status_code == 409


def test_restart_hashes_large_model_only_once(tmp_path: Path, monkeypatch):
    client = _client(tmp_path)
    token = _token(client)
    payload = _video_bytes(tmp_path)
    for _ in range(2):
        response = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                               headers={"X-Demo-Token": token})
        assert response.status_code == 202
    import adas_baselines.lane.demo_web as demo_web
    original = demo_web._sha256
    model = tmp_path / "model.onnx"
    calls = []

    def counted(path):
        if Path(path) == model:
            calls.append(1)
        return original(path)

    monkeypatch.setattr(demo_web, "_sha256", counted)
    fresh = _client(tmp_path)
    assert len(fresh.get("/api/jobs").json["jobs"]) == 2
    assert len(calls) == 1


def test_recent_jobs_are_ordered_by_creation_not_random_id(tmp_path: Path, monkeypatch):
    import adas_baselines.lane.demo_web as demo_web
    identifiers = iter(["f" * 32, "0" * 32])

    class FixedId:
        def __init__(self, value):
            self.hex = value

    monkeypatch.setattr(demo_web, "uuid4", lambda: FixedId(next(identifiers)))
    client = _client(tmp_path)
    token = _token(client)
    payload = _video_bytes(tmp_path)
    for _ in range(2):
        result = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                             headers={"X-Demo-Token": token})
        assert result.status_code == 202
    assert [row["job_id"] for row in client.get("/api/jobs").json["jobs"]] == ["0" * 32, "f" * 32]


def test_unexpected_probe_error_releases_busy_lock(tmp_path: Path, monkeypatch):
    client = _client(tmp_path)
    token = _token(client)
    payload = _video_bytes(tmp_path)
    import adas_baselines.lane.demo_web as demo_web

    def broken_probe(*args, **kwargs):
        raise RuntimeError("fixture decoder crash")

    monkeypatch.setattr(demo_web, "probe_video", broken_probe)
    for _ in range(2):
        result = client.post("/api/jobs", data={"video": (BytesIO(payload), "clip.mp4")},
                             headers={"X-Demo-Token": token})
        assert result.status_code == 500
        assert result.json["error"] == "VIDEO_PROBE_FAILED"
