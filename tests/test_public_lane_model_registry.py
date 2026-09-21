import json
import io
from pathlib import Path

import pytest

from scripts.public_lane_model_registry import (
    PUBLIC_LANE_MODELS,
    artifact_record,
    emit_json,
    validate_registry,
    write_download_receipt,
)


def test_public_model_registry_is_unique_pinned_and_licensed() -> None:
    validate_registry(PUBLIC_LANE_MODELS)

    assert {model.model_id for model in PUBLIC_LANE_MODELS} == {
        "clrnet-dla34-culane",
        "ufldv2-r34-culane",
        "ufldv2-r34-curvelanes",
        "laneatt-r34-culane",
    }
    assert all(len(model.repository_revision) == 40 for model in PUBLIC_LANE_MODELS)
    assert all(model.checkpoint_url.startswith("https://") for model in PUBLIC_LANE_MODELS)
    assert {model.license_spdx for model in PUBLIC_LANE_MODELS} == {"Apache-2.0", "MIT"}


def test_registry_rejects_duplicate_model_ids() -> None:
    with pytest.raises(ValueError, match="duplicate model_id"):
        validate_registry([PUBLIC_LANE_MODELS[0], PUBLIC_LANE_MODELS[0]])


def test_artifact_record_hashes_nonempty_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"public checkpoint")

    record = artifact_record(PUBLIC_LANE_MODELS[0], checkpoint)

    assert record["bytes"] == 17
    assert len(record["sha256"]) == 64
    assert record["human_verified"] is False
    assert record["release_class"] == "public-pretrained/machine-provisional"


def test_artifact_record_rejects_missing_or_empty_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        artifact_record(PUBLIC_LANE_MODELS[0], tmp_path / "missing.pth")
    empty = tmp_path / "empty.pth"
    empty.touch()
    with pytest.raises(ValueError, match="empty checkpoint"):
        artifact_record(PUBLIC_LANE_MODELS[0], empty)


def test_download_receipt_contains_all_models(tmp_path: Path) -> None:
    records = []
    for index, model in enumerate(PUBLIC_LANE_MODELS):
        checkpoint = tmp_path / f"{model.model_id}.pth"
        checkpoint.write_bytes(f"checkpoint-{index}".encode())
        records.append(artifact_record(model, checkpoint))
    output = tmp_path / "receipt.json"

    write_download_receipt(records, output)

    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["status"] == "PASS"
    assert receipt["human_verified"] is False
    assert len(receipt["models"]) == 4


def test_emit_json_handles_unicode_paths_on_legacy_windows_console() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")

    emit_json({"receipt": r"E:\Đồ án\receipt.json"}, stream=stream)
    stream.flush()

    assert "Đồ án" in raw.getvalue().decode("utf-8")
