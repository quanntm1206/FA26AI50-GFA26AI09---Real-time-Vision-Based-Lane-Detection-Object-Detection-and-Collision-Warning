import json
from pathlib import Path

import pytest

from adas_baselines.contracts import ExperimentContext
from adas_baselines.manifests import build_run_manifest, write_manifest
from scripts import stage_android_lane_model


def _write_lane_deployment(tmp_path: Path) -> Path:
    model = tmp_path / "lane.onnx"
    model.write_bytes(b"lane-model")
    deployment = tmp_path / "deployment.json"
    deployment.write_text(
        json.dumps(
            {
                "roles": {
                    "fallback": {
                        "decision": "frozen",
                        "model_id": "ufld-r18",
                        "onnx": str(model),
                        "onnx_sha256": stage_android_lane_model.sha256(model),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return deployment


def _write_detector_run(
    tmp_path: Path,
    *,
    coordinate_space: str = "original_image_pixels",
) -> tuple[Path, Path]:
    root = tmp_path / "detector-run"
    root.mkdir()
    model = root / "detector.onnx"
    model.write_bytes(b"detector-model")
    config = root / "config.json"
    config.write_text('{"imgsz":640,"model":"yolov10s"}\n', encoding="utf-8")
    decoder = root / "decoder.json"
    decoder.write_text(
        json.dumps(
            {
                "schema": "detection-decoder-v1",
                "output_names": ["output0"],
                "box_format": "xyxy",
                "coordinate_space": coordinate_space,
                "class_order": ["car", "bus", "truck", "person"],
                "confidence_threshold": 0.25,
                "nms_iou_threshold": 0.7,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    experiment = ExperimentContext(
        model_name="YOLOv10",
        model_variant="YOLOv10s-BDD100K",
        paper_reference="https://arxiv.org/abs/2405.14458",
        git_revision="0123456789abcdef0123456789abcdef01234567",
        seed=17,
        config_sha256=stage_android_lane_model.sha256(config),
        dataset="BDD100K",
        split="validation",
        split_manifest_sha256="1" * 64,
        image_width=640,
        image_height=640,
        preprocessing={
            "resize": [640, 640],
            "channel_order": "RGB",
            "normalization": "0_1",
        },
        hardware="RTX 4060",
        environment="detection-test",
        dependency_snapshot="requirements.lock sha256:" + "2" * 64,
        started_at="2026-09-28T00:00:00+00:00",
        finished_at="2026-09-28T01:00:00+00:00",
    )
    manifest = build_run_manifest(
        root,
        run_id="yolov10s-seed17",
        created_at="2026-09-28T01:00:00+00:00",
        adapter="yolov10-onnx",
        source="Triet frozen detector",
        artifacts={
            "model": model.name,
            "config": config.name,
            "decoder_spec": decoder.name,
        },
        experiment=experiment,
        metadata={
            "deployment": {
                "status": "frozen",
                "selection_split": "validation",
                "test_used_for_selection": False,
            }
        },
    )
    manifest_path = root / "run_manifest.json"
    write_manifest(manifest_path, manifest)
    return manifest_path, model


def test_stage_lane_model_writes_pinned_partial_manifest(tmp_path: Path) -> None:
    deployment = _write_lane_deployment(tmp_path)

    report = stage_android_lane_model.stage(
        deployment_manifest=deployment,
        role="fallback",
        assets_root=tmp_path / "assets",
        detector_onnx=None,
    )

    manifest = json.loads((tmp_path / "assets/models_manifest.json").read_text(encoding="utf-8"))
    assert report["status"] == "ready_for_lane_only_apk_build"
    assert manifest["models"]["lane"]["model_type"] == "ufld-r18"
    assert manifest["models"]["lane"]["sha256"] == stage_android_lane_model.sha256(
        tmp_path / "lane.onnx"
    )
    assert "detector" not in manifest["models"]


def test_stage_rejects_detector_without_run_manifest(tmp_path: Path) -> None:
    deployment = _write_lane_deployment(tmp_path)
    detector = tmp_path / "detector.onnx"
    detector.write_bytes(b"unproven-detector")

    with pytest.raises(ValueError, match="detector run manifest is required"):
        stage_android_lane_model.stage(
            deployment_manifest=deployment,
            role="fallback",
            assets_root=tmp_path / "assets",
            detector_onnx=detector,
        )


def test_stage_detector_from_validated_run_manifest_records_provenance(tmp_path: Path) -> None:
    deployment = _write_lane_deployment(tmp_path)
    detector_manifest, detector = _write_detector_run(tmp_path)

    report = stage_android_lane_model.stage(
        deployment_manifest=deployment,
        role="fallback",
        assets_root=tmp_path / "assets",
        detector_onnx=None,
        detector_run_manifest=detector_manifest,
    )

    staged_manifest = json.loads(
        (tmp_path / "assets/models_manifest.json").read_text(encoding="utf-8")
    )
    evidence = report["detector"]
    assert report["status"] == "ready_for_full_apk_build"
    assert report["ready_state_allowed"] is True
    assert staged_manifest["models"]["detector"]["sha256"] == stage_android_lane_model.sha256(detector)
    assert staged_manifest["models"]["detector"]["model_type"] == "YOLOv10s-BDD100K"
    assert evidence["run_manifest"] == str(detector_manifest.resolve())
    assert evidence["source_revision"] == "0123456789abcdef0123456789abcdef01234567"
    assert evidence["config_sha256"] == stage_android_lane_model.sha256(
        detector_manifest.parent / "config.json"
    )
    assert evidence["decoder_sha256"] == stage_android_lane_model.sha256(
        detector_manifest.parent / "decoder.json"
    )
    assert len(evidence["preprocessing_sha256"]) == 64
    assert evidence["coordinate_space"] == "original_image_pixels"


def test_stage_rejects_detector_decoder_outside_shared_coordinate_contract(tmp_path: Path) -> None:
    deployment = _write_lane_deployment(tmp_path)
    detector_manifest, _ = _write_detector_run(tmp_path, coordinate_space="model_input_pixels")

    with pytest.raises(ValueError, match="original_image_pixels"):
        stage_android_lane_model.stage(
            deployment_manifest=deployment,
            role="fallback",
            assets_root=tmp_path / "assets",
            detector_onnx=None,
            detector_run_manifest=detector_manifest,
        )


def test_stage_rejects_tampered_detector_handoff_artifact(tmp_path: Path) -> None:
    deployment = _write_lane_deployment(tmp_path)
    detector_manifest, _ = _write_detector_run(tmp_path)
    (detector_manifest.parent / "config.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch: config.json"):
        stage_android_lane_model.stage(
            deployment_manifest=deployment,
            role="fallback",
            assets_root=tmp_path / "assets",
            detector_onnx=None,
            detector_run_manifest=detector_manifest,
        )

