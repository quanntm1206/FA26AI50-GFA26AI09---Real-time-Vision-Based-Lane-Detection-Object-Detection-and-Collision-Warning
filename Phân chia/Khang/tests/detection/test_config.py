import json
from pathlib import Path

import pytest

from adas_baselines.detection.config import DetectionConfigError, load_detection_config, validate_detection_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("name", "epochs", "patience", "seed_count"),
    [("screening.yaml", 50, 10, 1), ("confirmation.yaml", 100, 15, 3)],
)
def test_repository_configs_have_required_budget(name: str, epochs: int, patience: int, seed_count: int) -> None:
    config = load_detection_config(ROOT / "configs" / "detection" / name)
    assert config["training"]["max_epochs"] == epochs
    assert config["training"]["patience"] == patience
    assert config["training"]["imgsz"] == 640
    assert config["training"]["augmentation_profile"] == "shared_bdd100k_v1"
    assert config["dataset"] == {
        "name": "BDD100K",
        "train_manifest": "manifests/bdd100k_train.json",
        "validation_manifest": "manifests/bdd100k_val.json",
    }
    assert len(config["training"]["seeds"]) == seed_count
    assert {candidate["effective_batch"] for candidate in config["candidates"]} == {16}
    assert {candidate["checkpoint"] for candidate in config["candidates"]} == {
        "yolov10n.pt",
        "yolov10s.pt",
        "yolov10m.pt",
    }


def _valid_screening_config() -> dict:
    return {
        "phase": "screening",
        "dataset": {"name": "BDD100K", "train_manifest": "manifests/bdd100k_train.json", "validation_manifest": "manifests/bdd100k_val.json"},
        "training": {"max_epochs": 50, "patience": 10, "imgsz": 640, "seeds": [17], "augmentation_profile": "shared_bdd100k_v1"},
        "candidates": [
            {"plan_name": "YOLOv10n", "checkpoint": "yolov10n.pt", "auto_download": False, "batch": 16, "accumulate": 1, "effective_batch": 16},
            {"plan_name": "YOLOv10s", "checkpoint": "yolov10s.pt", "auto_download": False, "batch": 16, "accumulate": 1, "effective_batch": 16},
            {"plan_name": "YOLOv10m", "checkpoint": "yolov10m.pt", "auto_download": False, "batch": 16, "accumulate": 1, "effective_batch": 16},
        ],
    }


def test_validation_rejects_download_urls() -> None:
    config = _valid_screening_config()
    config["candidates"][0]["checkpoint"] = "https://example.test/yolov10n.pt"
    with pytest.raises(DetectionConfigError, match="local .pt filename"):
        validate_detection_config(config)


def test_validation_rejects_unequal_effective_batches() -> None:
    config = _valid_screening_config()
    config["candidates"][1].update({"batch": 8, "effective_batch": 8})
    with pytest.raises(DetectionConfigError, match="same effective batch"):
        validate_detection_config(config)


def test_validation_requires_auto_download_to_be_disabled() -> None:
    config = _valid_screening_config()
    config["candidates"][0]["auto_download"] = True
    with pytest.raises(DetectionConfigError, match="auto_download must be false"):
        validate_detection_config(config)


def test_validation_rejects_wrong_screening_budget() -> None:
    config = _valid_screening_config()
    config["training"]["max_epochs"] = 51
    with pytest.raises(DetectionConfigError, match="epochs=50"):
        validate_detection_config(config)


def test_validation_rejects_uncontrolled_augmentation_profile() -> None:
    config = _valid_screening_config()
    config["training"]["augmentation_profile"] = "model-specific-defaults"
    with pytest.raises(DetectionConfigError, match="augmentation_profile"):
        validate_detection_config(config)


def test_validation_rejects_changed_dataset_split_contract() -> None:
    config = _valid_screening_config()
    config["dataset"]["validation_manifest"] = "manifests/private_test.json"
    with pytest.raises(DetectionConfigError, match="dataset split contract"):
        validate_detection_config(config)


def test_validation_rejects_invalid_accumulation_math() -> None:
    config = _valid_screening_config()
    config["candidates"][0].update({"batch": 8, "accumulate": 2, "effective_batch": 8})
    with pytest.raises(DetectionConfigError, match=r"batch \* accumulate"):
        validate_detection_config(config)


def test_validation_rejects_missing_or_mismatched_small_model_candidates() -> None:
    missing = _valid_screening_config()
    missing["candidates"].pop()
    with pytest.raises(DetectionConfigError, match="exactly the approved small-model set"):
        validate_detection_config(missing)

    mismatched = _valid_screening_config()
    mismatched["candidates"][2]["checkpoint"] = "yolov10l.pt"
    with pytest.raises(DetectionConfigError, match="YOLOv10m must map to yolov10m.pt"):
        validate_detection_config(mismatched)


def test_config_files_are_json_compatible_yaml_for_dependency_free_loading() -> None:
    path = ROOT / "configs" / "detection" / "screening.yaml"
    assert json.loads(path.read_text(encoding="utf-8"))["phase"] == "screening"
