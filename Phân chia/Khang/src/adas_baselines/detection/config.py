"""Dependency-free validation for detection experiment configs.

LOCKED FOR FAIR COMPARISON: approved models, dataset split, input size, seeds,
and shared budgets must not be changed for only one detector.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


APPROVED_SMALL_CHECKPOINTS = {
    "YOLOv10n": "yolov10n.pt",
    "YOLOv10s": "yolov10s.pt",
    "YOLOv10m": "yolov10m.pt",
}


class DetectionConfigError(ValueError):
    """Raised when a detection experiment config is unsafe or inconsistent."""


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DetectionConfigError(f"{field} must be a positive integer")
    return value


def validate_detection_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise DetectionConfigError("config must be an object")
    phase = config.get("phase")
    if phase not in {"screening", "confirmation"}:
        raise DetectionConfigError("phase must be screening or confirmation")
    expected_dataset = {
        "name": "BDD100K",
        "train_manifest": "manifests/bdd100k_train.json",
        "validation_manifest": "manifests/bdd100k_val.json",
    }
    if config.get("dataset") != expected_dataset:
        raise DetectionConfigError("dataset split contract must use the fixed BDD100K train/validation manifests")
    training = config.get("training")
    candidates = config.get("candidates")
    if not isinstance(training, Mapping) or not isinstance(candidates, list) or not candidates:
        raise DetectionConfigError("training and non-empty candidates are required")

    expected = {"screening": (50, 10, 1), "confirmation": (100, 15, 3)}[phase]
    epochs = _positive_int(training.get("max_epochs"), "training.max_epochs")
    patience = _positive_int(training.get("patience"), "training.patience")
    imgsz = _positive_int(training.get("imgsz"), "training.imgsz")
    if training.get("augmentation_profile") != "shared_bdd100k_v1":
        raise DetectionConfigError("training.augmentation_profile must be shared_bdd100k_v1")
    seeds = training.get("seeds")
    if (epochs, patience, imgsz) != (expected[0], expected[1], 640):
        raise DetectionConfigError(f"{phase} must use epochs={expected[0]}, patience={expected[1]}, imgsz=640")
    if not isinstance(seeds, list) or len(seeds) != expected[2] or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise DetectionConfigError(f"{phase} must define exactly {expected[2]} integer seed(s)")
    if len(set(seeds)) != len(seeds):
        raise DetectionConfigError("training seeds must be unique")

    effective_batches: set[int] = set()
    configured_models: set[str] = set()
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise DetectionConfigError(f"candidates[{index}] must be an object")
        plan_name = candidate.get("plan_name")
        if plan_name not in APPROVED_SMALL_CHECKPOINTS:
            raise DetectionConfigError("candidates must contain exactly the approved small-model set")
        if plan_name in configured_models:
            raise DetectionConfigError(f"duplicate candidate: {plan_name}")
        configured_models.add(plan_name)
        checkpoint = candidate.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint.endswith(".pt") or "://" in checkpoint:
            raise DetectionConfigError(f"candidates[{index}].checkpoint must be a local .pt filename")
        expected_checkpoint = APPROVED_SMALL_CHECKPOINTS[plan_name]
        if checkpoint != expected_checkpoint:
            raise DetectionConfigError(f"{plan_name} must map to {expected_checkpoint}")
        if candidate.get("auto_download") is not False:
            raise DetectionConfigError(f"candidates[{index}].auto_download must be false")
        batch = _positive_int(candidate.get("batch"), f"candidates[{index}].batch")
        accumulate = _positive_int(candidate.get("accumulate"), f"candidates[{index}].accumulate")
        effective = _positive_int(candidate.get("effective_batch"), f"candidates[{index}].effective_batch")
        if batch * accumulate != effective:
            raise DetectionConfigError(f"candidates[{index}].effective_batch must equal batch * accumulate")
        effective_batches.add(effective)
    if len(effective_batches) != 1:
        raise DetectionConfigError("all candidates must use the same effective batch")
    if configured_models != set(APPROVED_SMALL_CHECKPOINTS):
        raise DetectionConfigError("candidates must contain exactly the approved small-model set")
    return dict(config)


def load_detection_config(path: str | Path) -> dict[str, Any]:
    """Load JSON-compatible YAML, keeping validation free of PyYAML."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_detection_config(config)
