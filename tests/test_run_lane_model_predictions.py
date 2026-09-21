from pathlib import Path
import types

import numpy as np
import pytest

from scripts.run_lane_model_predictions import (
    checkpoint_provenance,
    confidence_threshold_for,
    decode_ufld,
    ensure_mmcv_runner,
    model_runtime_spec,
    normalize_clrnet_confidence,
    prepare_clrnet_image,
    pure_lane_nms,
    validate_clrnet_checkpoint_result,
    verify_repository_revision,
)


def test_decode_ufld_maps_valid_anchors_to_original_image() -> None:
    logits = np.full((201, 18, 4), -10.0, dtype=np.float32)
    logits[200, :, :] = 10.0
    logits[99, 8:18, 1] = 20.0
    logits[200, 8:18, 1] = -10.0

    lanes = decode_ufld(logits, width=1000, height=500)

    assert len(lanes) == 1
    assert len(lanes[0]["points_px"]) == 10
    assert all(0 <= x < 1000 and 0 <= y < 500 for x, y in lanes[0]["points_px"])
    assert 0.99 <= lanes[0]["confidence"] <= 1.0


def test_pure_lane_nms_keeps_highest_scored_non_overlapping_lanes() -> None:
    boxes = np.zeros((3, 77), dtype=np.float32)
    boxes[:, 2] = 0
    boxes[:, 4] = 10
    boxes[0, 5:15] = 100
    boxes[1, 5:15] = 102
    boxes[2, 5:15] = 300

    keep, count, parents = pure_lane_nms(boxes, np.array([0.9, 0.8, 0.7]), overlap=5, top_k=4)

    assert keep[:count].tolist() == [0, 2]
    assert parents.tolist() == [1, 1, 2]


def test_checkpoint_provenance_records_sha256(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    value = checkpoint_provenance(checkpoint, model_id="model", repository_revision="abc123")

    assert value["model_id"] == "model"
    assert value["repository_revision"] == "abc123"
    assert value["checkpoint_sha256"] == "47320987f9a49d5b00119b960f247a956773f57543982b8bfcb6da5bb3afd9ef"


def test_clrnet_checkpoint_allows_only_regenerated_buffers() -> None:
    class Result:
        missing_keys = ["heads.prior_ys", "heads.criterion.weight"]
        unexpected_keys = []

    validate_clrnet_checkpoint_result(Result())


def test_repository_revision_must_match_checkout(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True)
    (tmp_path / "file.txt").write_text("value", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "file.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "test"], check=True)
    revision = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()

    assert verify_repository_revision(tmp_path, revision) == revision
    (tmp_path / "file.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checkout is dirty"):
        verify_repository_revision(tmp_path, revision)
    with pytest.raises(ValueError, match="revision mismatch"):
        verify_repository_revision(tmp_path, "0" * 40)


def test_public_model_runtime_specs_select_matching_architectures() -> None:
    clrnet = model_runtime_spec("clrnet-dla34-culane")
    laneatt = model_runtime_spec("laneatt-r34-culane")

    assert clrnet == {
        "family": "clrnet",
        "config": "configs/clrnet/clr_dla34_culane.py",
    }
    assert laneatt == {"family": "laneatt", "backbone": "resnet34"}


def test_model_runtime_spec_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unsupported model"):
        model_runtime_spec("unknown")


def test_clrnet_compatibility_preserves_real_mmcv_runner_symbols() -> None:
    sentinel = object()
    runner = types.SimpleNamespace(Sequential=sentinel)

    resolved = ensure_mmcv_runner(lambda name: runner)

    assert resolved.Sequential is sentinel
    assert callable(resolved.auto_fp16)


def test_clrnet_preprocessing_uses_official_unit_bgr_scale() -> None:
    image = np.full((590, 1640, 3), 200, dtype=np.uint8)
    cfg = types.SimpleNamespace(cut_height=270, ori_img_h=590, img_w=800, img_h=320)

    tensor = prepare_clrnet_image(image, cfg)

    assert tensor.shape == (3, 320, 800)
    assert float(tensor.max()) == pytest.approx(200 / 255.0)


def test_public_pilot_can_use_explicit_candidate_thresholds() -> None:
    assert confidence_threshold_for("clrnet-dla34-culane", None) == 0.4
    assert confidence_threshold_for("laneatt-r34-culane", 0.2) == 0.2
    with pytest.raises(ValueError, match="between 0 and 1"):
        confidence_threshold_for("laneatt-r34-culane", 1.5)


def test_clrnet_logit_confidence_is_normalized_for_ensemble() -> None:
    assert normalize_clrnet_confidence(0.0) == pytest.approx(0.5)
    assert 0.0 < normalize_clrnet_confidence(-1.0) < 0.5
    assert 0.5 < normalize_clrnet_confidence(1.0) < 1.0
