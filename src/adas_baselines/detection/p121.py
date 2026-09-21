"""Fail-closed workflow for synthetic-only P.121 detector pretraining.

This module is intentionally separate from ``detection.config``. The latter is
the locked BDD100K comparison contract; P.121 is a specialist pretraining task
with no real validation/test set yet.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any


class P121ConfigError(ValueError):
    """Raised when P.121 pretraining could leak synthetic data or auto-download."""


_TOP_LEVEL_KEYS = {"experiment", "task", "dataset", "model", "training", "artifacts", "reporting"}
_DATASET_KEYS = {
    "name",
    "source_kind",
    "root_env",
    "data_yaml",
    "validation_split",
    "test_split",
}
_MODEL_KEYS = {"family", "variant", "checkpoint_root_env", "checkpoint", "auto_download"}
_TRAINING_KEYS = {
    "epochs",
    "imgsz",
    "batch",
    "workers",
    "seed",
    "device",
    "amp",
    "deterministic",
    "validation_enabled",
}
_ARTIFACT_KEYS = {"root", "run_name"}
_REPORTING_KEYS = {"final_metrics_allowed", "warning"}
_YAML_TOP_LEVEL_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):")


def _expect_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise P121ConfigError(f"{field} must be an object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], field: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise P121ConfigError(f"{field} keys mismatch; missing={missing}, extra={extra}")


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise P121ConfigError(f"{field} must be a positive integer")
    return value


def _relative_path(value: Any, field: str, *, suffix: str | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise P121ConfigError(f"{field} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise P121ConfigError(f"{field} must stay inside its configured root")
    if suffix is not None and path.suffix.lower() != suffix:
        raise P121ConfigError(f"{field} must end with {suffix}")
    return value


def validate_p121_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the separate synthetic-only P.121 pretraining contract."""

    config = _expect_mapping(config, "config")
    _exact_keys(config, _TOP_LEVEL_KEYS, "config")
    if config["experiment"] != "p121_synthetic_pretraining_v1":
        raise P121ConfigError("experiment must be p121_synthetic_pretraining_v1")
    if config["task"] != "detect":
        raise P121ConfigError("task must be detect")

    dataset = _expect_mapping(config["dataset"], "dataset")
    _exact_keys(dataset, _DATASET_KEYS, "dataset")
    if dataset["name"] != "Vietnam_P121_CUSTOM" or dataset["source_kind"] != "synthetic_train_only":
        raise P121ConfigError("dataset must be the Vietnam P.121 synthetic train-only package")
    if dataset["root_env"] != "ADAS_DATA_ROOT":
        raise P121ConfigError("dataset.root_env must be ADAS_DATA_ROOT")
    _relative_path(dataset["data_yaml"], "dataset.data_yaml", suffix=".yaml")
    if dataset["validation_split"] is not None or dataset["test_split"] is not None:
        raise P121ConfigError("synthetic P.121 data is train-only; validation/test must be null")

    model = _expect_mapping(config["model"], "model")
    _exact_keys(model, _MODEL_KEYS, "model")
    if (model["family"], model["variant"]) != ("YOLOv10", "YOLOv10s"):
        raise P121ConfigError("the frozen reference for this pretraining workflow is YOLOv10s")
    if model["checkpoint_root_env"] != "ADAS_CHECKPOINT_ROOT":
        raise P121ConfigError("model.checkpoint_root_env must be ADAS_CHECKPOINT_ROOT")
    _relative_path(model["checkpoint"], "model.checkpoint", suffix=".pt")
    if model["auto_download"] is not False:
        raise P121ConfigError("model.auto_download must be false")

    training = _expect_mapping(config["training"], "training")
    _exact_keys(training, _TRAINING_KEYS, "training")
    for field in ("epochs", "imgsz", "batch", "workers"):
        _positive_int(training[field], f"training.{field}")
    if isinstance(training["seed"], bool) or not isinstance(training["seed"], int) or training["seed"] < 0:
        raise P121ConfigError("training.seed must be a non-negative integer")
    if not isinstance(training["device"], (int, str)) or isinstance(training["device"], bool):
        raise P121ConfigError("training.device must be an integer or string")
    for field in ("amp", "deterministic"):
        if not isinstance(training[field], bool):
            raise P121ConfigError(f"training.{field} must be boolean")
    if training["validation_enabled"] is not False:
        raise P121ConfigError("training.validation_enabled must be false until a real validation set exists")

    artifacts = _expect_mapping(config["artifacts"], "artifacts")
    _exact_keys(artifacts, _ARTIFACT_KEYS, "artifacts")
    _relative_path(artifacts["root"], "artifacts.root")
    if not isinstance(artifacts["run_name"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", artifacts["run_name"]):
        raise P121ConfigError("artifacts.run_name must use only letters, numbers, dot, dash or underscore")

    reporting = _expect_mapping(config["reporting"], "reporting")
    _exact_keys(reporting, _REPORTING_KEYS, "reporting")
    if reporting["final_metrics_allowed"] is not False:
        raise P121ConfigError("reporting.final_metrics_allowed must be false for synthetic-only training")
    if not isinstance(reporting["warning"], str) or "not a real-world benchmark" not in reporting["warning"]:
        raise P121ConfigError("reporting.warning must state that this is not a real-world benchmark")
    return dict(config)


def load_p121_config(path: str | Path) -> dict[str, Any]:
    """Load the JSON-compatible YAML config without requiring PyYAML."""

    config_path = Path(path)
    try:
        value = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise P121ConfigError(f"cannot load P.121 config {config_path}: {error}") from error
    return validate_p121_config(value)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _root_from_argument_or_env(value: str | Path | None, env_name: str) -> Path | None:
    if value is not None:
        return Path(value).expanduser().resolve()
    raw = os.environ.get(env_name)
    return Path(raw).expanduser().resolve() if raw else None


def _dataset_yaml_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line or raw_line[0].isspace() or raw_line.lstrip().startswith("#"):
            continue
        match = _YAML_TOP_LEVEL_KEY.match(raw_line)
        if match:
            keys.add(match.group(1))
    return keys


def build_p121_preflight(
    config_path: str | Path,
    *,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    require_checkpoint: bool = False,
) -> dict[str, Any]:
    """Resolve local inputs and report readiness without importing GPU libraries."""

    config_path = Path(config_path).resolve()
    config = load_p121_config(config_path)
    resolved_data_root = _root_from_argument_or_env(data_root, config["dataset"]["root_env"])
    resolved_checkpoint_root = _root_from_argument_or_env(
        checkpoint_root, config["model"]["checkpoint_root_env"]
    )
    data_yaml = (
        (resolved_data_root / config["dataset"]["data_yaml"]).resolve()
        if resolved_data_root is not None
        else None
    )
    checkpoint = (
        (resolved_checkpoint_root / config["model"]["checkpoint"]).resolve()
        if resolved_checkpoint_root is not None
        else None
    )

    dataset_ready = False
    image_count = 0
    label_count = 0
    data_yaml_hash = None
    if data_yaml is not None and data_yaml.is_file():
        keys = _dataset_yaml_keys(data_yaml)
        if "val" in keys or "test" in keys:
            raise P121ConfigError("synthetic train-only data YAML must not contain val or test entries")
        required = {"path", "train", "nc", "names"}
        if not required.issubset(keys):
            raise P121ConfigError(f"data YAML is missing required keys: {sorted(required - keys)}")
        dataset_dir = data_yaml.parent
        image_dir = dataset_dir / "images" / "train"
        label_dir = dataset_dir / "labels" / "train"
        if image_dir.is_dir() and label_dir.is_dir():
            image_count = sum(1 for item in image_dir.iterdir() if item.is_file())
            label_count = sum(1 for item in label_dir.iterdir() if item.is_file())
            dataset_ready = image_count > 0 and image_count == label_count
        data_yaml_hash = _sha256_file(data_yaml)

    checkpoint_ready = checkpoint is not None and checkpoint.is_file()
    if require_checkpoint and not checkpoint_ready:
        raise P121ConfigError(f"local checkpoint not found: {checkpoint}")
    if require_checkpoint and not dataset_ready:
        raise P121ConfigError(
            f"P.121 train-only dataset is incomplete: yaml={data_yaml}, images={image_count}, labels={label_count}"
        )

    return {
        "experiment": config["experiment"],
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "data_root": str(resolved_data_root) if resolved_data_root is not None else None,
        "data_yaml": str(data_yaml) if data_yaml is not None else None,
        "data_yaml_sha256": data_yaml_hash,
        "dataset_ready": dataset_ready,
        "train_images": image_count,
        "train_labels": label_count,
        "checkpoint_root": str(resolved_checkpoint_root) if resolved_checkpoint_root is not None else None,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": _sha256_file(checkpoint) if checkpoint_ready else None,
        "checkpoint_ready": checkpoint_ready,
        "ready_for_training": dataset_ready and checkpoint_ready,
        "auto_download": False,
        "validation_enabled": False,
        "final_metrics_allowed": False,
        "warning": config["reporting"]["warning"],
    }


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _runtime_metadata() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ultralytics": _package_version("ultralytics"),
        "torch": _package_version("torch"),
        "cuda_available": None,
        "gpu": None,
    }
    try:
        torch = import_module("torch")
        result["cuda_available"] = bool(torch.cuda.is_available())
        if result["cuda_available"]:
            result["gpu"] = str(torch.cuda.get_device_name(0))
    except (ImportError, AttributeError, RuntimeError):
        pass
    return result


def _default_model_factory(weights: str) -> Any:
    try:
        yolo = import_module("ultralytics").YOLO
    except (ImportError, AttributeError) as error:
        raise P121ConfigError("ultralytics is not installed in the active detection environment") from error
    return yolo(weights)


def run_p121_training(
    config_path: str | Path,
    *,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    project_root: str | Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run local-only YOLO training and save provenance before and after the call."""

    config_path = Path(config_path).resolve()
    config = load_p121_config(config_path)
    preflight = build_p121_preflight(
        config_path,
        data_root=data_root,
        checkpoint_root=checkpoint_root,
        require_checkpoint=True,
    )
    root = Path(project_root).resolve() if project_root is not None else config_path.parents[2]
    artifact_dir = (root / config["artifacts"]["root"] / config["artifacts"]["run_name"]).resolve()
    if artifact_dir.exists():
        raise P121ConfigError(f"artifact directory already exists; choose a new run_name: {artifact_dir}")
    artifact_dir.mkdir(parents=True)

    source_yaml = Path(preflight["data_yaml"])
    dataset_dir = source_yaml.parent.resolve()
    resolved_yaml = artifact_dir / "resolved_train_only.yaml"
    resolved_yaml.write_text(
        "\n".join(
            [
                f"path: {json.dumps(str(dataset_dir))}",
                "train: images/train",
                "nc: 1",
                "names:",
                "  0: P.121",
                "",
            ]
        ),
        encoding="utf-8",
    )
    run_started = datetime.now(timezone.utc).isoformat()
    preflight_payload = {
        **preflight,
        "started_at": run_started,
        "runtime": _runtime_metadata(),
        "resolved_data_yaml": str(resolved_yaml),
        "resolved_data_yaml_sha256": _sha256_file(resolved_yaml),
    }
    (artifact_dir / "preflight.json").write_text(
        json.dumps(preflight_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    training = config["training"]
    factory = model_factory or _default_model_factory
    model = factory(str(Path(preflight["checkpoint"]).resolve()))
    kwargs = {
        "data": str(resolved_yaml),
        "epochs": training["epochs"],
        "imgsz": training["imgsz"],
        "batch": training["batch"],
        "workers": training["workers"],
        "seed": training["seed"],
        "device": training["device"],
        "amp": training["amp"],
        "deterministic": training["deterministic"],
        "val": False,
        "project": str(artifact_dir),
        "name": "ultralytics",
        "exist_ok": False,
        "plots": True,
        "verbose": True,
    }
    model.train(**kwargs)
    summary = {
        "status": "completed",
        "experiment": config["experiment"],
        "artifact_dir": str(artifact_dir),
        "started_at": run_started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "training_diagnostics_only": True,
        "final_metrics_allowed": False,
        "warning": config["reporting"]["warning"],
        "ultralytics_output": str(artifact_dir / "ultralytics"),
    }
    (artifact_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary

