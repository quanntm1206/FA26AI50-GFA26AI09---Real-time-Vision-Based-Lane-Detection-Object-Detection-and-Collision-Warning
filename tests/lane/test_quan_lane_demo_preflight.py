"""Preflight is read-only and rejects missing model/output resources."""

import hashlib
import json
from pathlib import Path

import pytest

from adas_baselines.lane.demo_preflight import preflight_demo


def test_preflight_valid_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assets = tmp_path / "assets" / "models"
    assets.mkdir(parents=True)
    model = assets / "lane_detector.onnx"
    model.write_bytes(b"fixture")
    manifest = assets / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0", "models": {
        "lane": {"model_type": "ufld-r18", "path": "models/lane_detector.onnx",
                 "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}}}))
    import adas_baselines.lane.demo_preflight as demo_preflight
    monkeypatch.setattr(demo_preflight, "_check_model_runtime", lambda path: {
        "provider": "CPUExecutionProvider", "input": "images", "output": "logits"})
    monkeypatch.setattr(demo_preflight, "_check_model_inference", lambda path: {
        "synthetic_frame": "black_160x90_uint8", "claim_scope": "runtime_smoke_not_accuracy"})
    report = preflight_demo(manifest, tmp_path / "outputs", min_free_bytes=1)
    assert report["status"] == "ready"
    assert report["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert report["model_runtime"]["input"] == "images"
    assert report["model_inference"]["claim_scope"] == "runtime_smoke_not_accuracy"


def test_preflight_fails_closed_on_hash_or_disk(tmp_path: Path):
    manifest = tmp_path / "missing.json"
    assert preflight_demo(manifest, tmp_path / "outputs")["status"] == "blocked"
    assets = tmp_path / "assets" / "models"
    assets.mkdir(parents=True)
    model = assets / "lane_detector.onnx"
    model.write_bytes(b"fixture")
    manifest = assets / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0", "models": {
        "lane": {"model_type": "ufld-r18", "path": "models/lane_detector.onnx",
                 "sha256": "0" * 64}}}))
    assert "MODEL_MANIFEST_INVALID" in preflight_demo(manifest, tmp_path / "outputs")["blockers"]
    manifest.write_text(manifest.read_text().replace("0" * 64,
        hashlib.sha256(model.read_bytes()).hexdigest()))
    assert "DISK_SPACE_LOW" in preflight_demo(manifest, tmp_path / "outputs",
                                  min_free_bytes=10 ** 18)["blockers"]


def test_preflight_blocks_bad_onnx_runtime_without_promoting_hash_only_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    assets = tmp_path / "assets" / "models"
    assets.mkdir(parents=True)
    model = assets / "lane_detector.onnx"
    model.write_bytes(b"hash-valid-but-not-onnx")
    manifest = assets / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0", "models": {
        "lane": {"model_type": "ufld-r18", "path": "models/lane_detector.onnx",
                 "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}}}))
    import adas_baselines.lane.demo_preflight as demo_preflight
    monkeypatch.setattr(demo_preflight, "_check_model_runtime",
                        lambda path: (_ for _ in ()).throw(ValueError("bad graph")))
    report = preflight_demo(manifest, tmp_path / "outputs", min_free_bytes=1)
    assert report["status"] == "blocked"
    assert "MODEL_RUNTIME_INVALID" in report["blockers"]
    assert report["model_runtime_error"] == "ValueError: bad graph"


def test_actual_hash_valid_non_onnx_fixture_is_blocked(tmp_path: Path):
    assets = tmp_path / "assets" / "models"
    assets.mkdir(parents=True)
    model = assets / "lane_detector.onnx"
    model.write_bytes(b"hash-valid-but-not-onnx")
    manifest = assets / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0", "models": {
        "lane": {"model_type": "ufld-r18", "path": "models/lane_detector.onnx",
                 "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}}}))
    report = preflight_demo(manifest, tmp_path / "outputs", min_free_bytes=1)
    assert report["status"] == "blocked"
    assert "MODEL_RUNTIME_INVALID" in report["blockers"]


def test_preflight_blocks_model_that_opens_but_fails_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    assets = tmp_path / "assets" / "models"
    assets.mkdir(parents=True)
    model = assets / "lane_detector.onnx"
    model.write_bytes(b"fixture")
    manifest = assets / "models_manifest.json"
    manifest.write_text(json.dumps({"protocol_version": "1.0", "models": {
        "lane": {"model_type": "ufld-r18", "path": "models/lane_detector.onnx",
                 "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}}}))
    import adas_baselines.lane.demo_preflight as demo_preflight
    monkeypatch.setattr(demo_preflight, "_check_model_runtime", lambda path: {
        "provider": "CPUExecutionProvider", "input": "images", "output": "logits"})
    monkeypatch.setattr(demo_preflight, "_check_model_inference",
                        lambda path: (_ for _ in ()).throw(RuntimeError("session run failed")))
    report = preflight_demo(manifest, tmp_path / "outputs", min_free_bytes=1)
    assert report["status"] == "blocked"
    assert "MODEL_INFERENCE_INVALID" in report["blockers"]
    assert report["model_inference_error"] == "RuntimeError: session run failed"
