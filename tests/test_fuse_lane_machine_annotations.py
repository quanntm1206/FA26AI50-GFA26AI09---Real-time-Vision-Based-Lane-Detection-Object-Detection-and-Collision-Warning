import json
from pathlib import Path

import cv2
import numpy as np

from scripts.fuse_lane_machine_annotations import classical_lane_candidates, fuse_machine_annotations


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_fusion_keeps_machine_status_and_unknown_legal_semantics(tmp_path: Path) -> None:
    data_root = tmp_path / "Đồ án"
    data_root.mkdir()
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.line(image, (80, 99), (95, 40), (255, 255, 255), 4)
    image_path = data_root / "image.jpg"
    cv2.imencode(".jpg", image)[1].tofile(image_path)
    manifest = tmp_path / "manifest.jsonl"
    primary = tmp_path / "primary.jsonl"
    review = tmp_path / "review.jsonl"
    output = tmp_path / "canonical.jsonl"
    eligible = tmp_path / "eligible.jsonl"
    _jsonl(
        manifest,
        [
            {
                "image_id": "frame-1",
                "image_path": "image.jpg",
                "proposed_split": "train",
                "width": 200,
                "height": 100,
                "screening_status": "machine_approved",
                "annotation_status": "machine_pending",
                "machine_screening": {"agent_id": "screen", "human_verified": False},
                "markings": [],
                "boundary_groups": [],
            }
        ],
    )
    model = {"model_id": "primary", "repository_revision": "abc", "checkpoint_sha256": "1" * 64}
    _jsonl(primary, [{"image_id": "frame-1", "width": 200, "height": 100, "model": model, "lanes": [{"points_px": [[80, 99], [95, 40]], "confidence": 0.9}]}])
    _jsonl(review, [{"image_id": "frame-1", "width": 200, "height": 100, "model": {**model, "model_id": "review"}, "lanes": [{"points_px": [[82, 99], [96, 40]], "confidence": 0.8}]}])

    report = fuse_machine_annotations(
        manifest,
        primary,
        review,
        data_root=data_root,
        output_path=output,
        eligible_output_path=eligible,
    )

    row = json.loads(output.read_text(encoding="utf-8"))
    assert report["release_class"] == "machine-reviewed/provisional"
    assert row["annotation_status"] == "machine_provisional"
    assert row["markings"][0]["review_status"] == "pending"
    assert row["boundary_groups"][0]["direction_role"] == "unknown"
    assert row["machine_annotation"]["human_verified"] is False
    assert row["machine_annotation"]["geometry_sources"] == ["dual_model"]
    assert row["machine_annotation"]["quality_tier"] == "high"
    assert row["machine_annotation"]["training_eligible"] is True
    assert json.loads(eligible.read_text(encoding="utf-8"))["image_id"] == "frame-1"
    assert "reviewer_id" not in row


def test_classical_fallback_detects_clear_lane_lines() -> None:
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.line(image, (120, 199), (180, 100), (255, 255, 255), 8)
    cv2.line(image, (280, 199), (220, 100), (0, 255, 255), 8)

    lanes = classical_lane_candidates(image)

    assert len(lanes) >= 2
    assert all(len(lane["points_px"]) >= 2 for lane in lanes)


def test_classical_fallback_rejects_vertical_edge_clutter() -> None:
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.line(image, (5, 199), (20, 90), (255, 255, 255), 8)
    cv2.line(image, (395, 199), (380, 90), (255, 255, 255), 8)

    assert classical_lane_candidates(image) == []
