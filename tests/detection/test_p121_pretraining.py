import json
from pathlib import Path

import pytest

from adas_baselines.detection.p121 import (
    P121ConfigError,
    build_p121_preflight,
    load_p121_config,
    run_p121_training,
    validate_p121_config,
)


ROOT = Path(__file__).resolve().parents[2]


def _valid_config() -> dict:
    return {
        "experiment": "p121_synthetic_pretraining_v1",
        "task": "detect",
        "dataset": {
            "name": "Vietnam_P121_CUSTOM",
            "source_kind": "synthetic_train_only",
            "root_env": "ADAS_DATA_ROOT",
            "data_yaml": "staging/Vietnam_P121_CUSTOM/yolo_train_v2/data_train_only.yaml",
            "validation_split": None,
            "test_split": None,
        },
        "model": {
            "family": "YOLOv10",
            "variant": "YOLOv10s",
            "checkpoint_root_env": "ADAS_CHECKPOINT_ROOT",
            "checkpoint": "detection/yolov10s.pt",
            "auto_download": False,
        },
        "training": {
            "epochs": 50,
            "imgsz": 640,
            "batch": 16,
            "workers": 8,
            "seed": 17,
            "device": 0,
            "amp": True,
            "deterministic": True,
            "validation_enabled": False,
        },
        "artifacts": {
            "root": "artifacts/detection/p121_pretraining",
            "run_name": "yolov10s_synthetic_v2",
        },
        "reporting": {
            "final_metrics_allowed": False,
            "warning": "Synthetic-only results are training diagnostics, not a real-world benchmark.",
        },
    }


def _write_dataset(root: Path, *, include_val: bool = False) -> Path:
    dataset = root / "staging" / "Vietnam_P121_CUSTOM" / "yolo_train_v2"
    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "labels" / "train").mkdir(parents=True)
    yaml_lines = ["path: .", "train: images/train"]
    if include_val:
        yaml_lines.append("val: images/train")
    yaml_lines.extend(["nc: 1", "names:", "  0: P.121"])
    path = dataset / "data_train_only.yaml"
    path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (dataset / "images" / "train" / "sample.jpg").write_bytes(b"image fixture")
    (dataset / "labels" / "train" / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return path


def test_repository_config_is_separate_train_only_experiment() -> None:
    config = load_p121_config(ROOT / "configs" / "detection" / "p121_pretraining.yaml")
    assert config["dataset"]["source_kind"] == "synthetic_train_only"
    assert config["dataset"]["validation_split"] is None
    assert config["dataset"]["test_split"] is None
    assert config["model"]["auto_download"] is False
    assert config["training"]["validation_enabled"] is False
    assert config["reporting"]["final_metrics_allowed"] is False


@pytest.mark.parametrize("field", ["validation_split", "test_split"])
def test_config_rejects_synthetic_validation_or_test(field: str) -> None:
    config = _valid_config()
    config["dataset"][field] = "images/train"
    with pytest.raises(P121ConfigError, match="train-only"):
        validate_p121_config(config)


def test_config_rejects_auto_download_and_final_metric_claims() -> None:
    auto_download = _valid_config()
    auto_download["model"]["auto_download"] = True
    with pytest.raises(P121ConfigError, match="auto_download"):
        validate_p121_config(auto_download)

    metrics = _valid_config()
    metrics["reporting"]["final_metrics_allowed"] = True
    with pytest.raises(P121ConfigError, match="final_metrics_allowed"):
        validate_p121_config(metrics)


def test_preflight_smoke_can_report_missing_checkpoint_without_downloading(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_valid_config()), encoding="utf-8")

    report = build_p121_preflight(
        config_path,
        data_root=tmp_path,
        checkpoint_root=tmp_path / "checkpoints",
        require_checkpoint=False,
    )

    assert report["dataset_ready"] is True
    assert report["checkpoint_ready"] is False
    assert report["ready_for_training"] is False
    assert report["auto_download"] is False
    assert report["data_yaml_sha256"]
    assert report["checkpoint_sha256"] is None


def test_preflight_full_run_requires_local_checkpoint(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_valid_config()), encoding="utf-8")

    with pytest.raises(P121ConfigError, match="checkpoint not found"):
        build_p121_preflight(
            config_path,
            data_root=tmp_path,
            checkpoint_root=tmp_path / "checkpoints",
            require_checkpoint=True,
        )


def test_preflight_rejects_dataset_yaml_that_exposes_synthetic_validation(tmp_path: Path) -> None:
    _write_dataset(tmp_path, include_val=True)
    checkpoint = tmp_path / "checkpoints" / "detection" / "yolov10s.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"local checkpoint fixture")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_valid_config()), encoding="utf-8")

    with pytest.raises(P121ConfigError, match="must not contain val or test"):
        build_p121_preflight(
            config_path,
            data_root=tmp_path,
            checkpoint_root=tmp_path / "checkpoints",
            require_checkpoint=True,
        )


def test_training_uses_local_weights_and_writes_reproducibility_artifacts(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    checkpoint = tmp_path / "checkpoints" / "detection" / "yolov10s.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"local checkpoint fixture")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_valid_config()), encoding="utf-8")
    calls: dict = {}

    class FakeModel:
        def __init__(self, weights: str) -> None:
            calls["weights"] = weights

        def train(self, **kwargs):
            calls["kwargs"] = kwargs
            return {"status": "ok"}

    summary = run_p121_training(
        config_path,
        data_root=tmp_path,
        checkpoint_root=tmp_path / "checkpoints",
        project_root=tmp_path,
        model_factory=FakeModel,
    )

    assert calls["weights"] == str(checkpoint.resolve())
    assert calls["kwargs"]["val"] is False
    assert calls["kwargs"]["data"].endswith("resolved_train_only.yaml")
    assert calls["kwargs"]["seed"] == 17
    assert summary["status"] == "completed"
    artifact_dir = Path(summary["artifact_dir"])
    assert (artifact_dir / "preflight.json").is_file()
    assert (artifact_dir / "resolved_train_only.yaml").is_file()
    assert (artifact_dir / "training_summary.json").is_file()
    assert "val:" not in (artifact_dir / "resolved_train_only.yaml").read_text(encoding="utf-8")
