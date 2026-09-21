import json
from pathlib import Path

import cv2
import numpy as np

from scripts.render_lane_public_pilot import evaluate_promotion, render_comparison_card, render_pilot_gallery


def _row(image_id: str, tier: str, markings: list[dict] | None = None) -> dict:
    return {
        "image_id": image_id,
        "image_path": f"images/{image_id}.jpg",
        "width": 120,
        "height": 80,
        "proposed_split": "train",
        "markings": markings or [],
        "boundary_groups": [],
        "machine_annotation": {"quality_tier": tier, "human_verified": False},
    }


def test_render_comparison_card_handles_missing_and_changed_lanes() -> None:
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    marking = {
        "marking_id": "m1",
        "boundary_group_id": "g1",
        "polyline_px": [[20, 79], [50, 30]],
        "color": "unknown",
        "style": "unknown",
        "occluded": False,
        "truncated": True,
        "review_status": "pending",
    }

    card = render_comparison_card(image, _row("a", "unresolved"), _row("a", "medium", [marking]))

    assert card.shape[1] == 360
    assert card.shape[0] > 80
    assert int(card[:, 240:, 1].max()) > 0


def test_promotion_gate_requires_improved_unresolved_and_consensus() -> None:
    decision = evaluate_promotion(
        old_tiers={"unresolved": 20, "low": 30},
        new_tiers={"unresolved": 10, "medium": 40},
        processed=50,
        sealed_test_images=0,
        fabricated_human_review_fields=0,
        consensus_ratio=0.8,
        validator_errors=0,
    )

    assert decision["decision"] == "PROMOTE_FULL_RUN"
    failed = evaluate_promotion(
        old_tiers={"unresolved": 20},
        new_tiers={"unresolved": 20},
        processed=50,
        sealed_test_images=0,
        fabricated_human_review_fields=0,
        consensus_ratio=0.8,
        validator_errors=0,
    )
    assert failed["decision"] == "STOP_PILOT_FAILED"


def test_gallery_writes_one_card_per_frame_and_contact_sheet(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    cv2.imencode(".jpg", image)[1].tofile(data_root / "images" / "a.jpg")
    old_path, new_path = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old_path.write_text(json.dumps(_row("a", "unresolved")) + "\n", encoding="utf-8")
    new_path.write_text(json.dumps(_row("a", "medium")) + "\n", encoding="utf-8")
    ensemble_report = tmp_path / "ensemble.json"
    ensemble_report.write_text(
        json.dumps({"two_model_consensus_ratio": 1.0, "frames_with_two_model_consensus": 1}),
        encoding="utf-8",
    )

    result = render_pilot_gallery(
        old_path,
        new_path,
        data_root=data_root,
        output_dir=tmp_path / "gallery",
        report_path=tmp_path / "report.json",
        ensemble_report_path=ensemble_report,
        expected_images=1,
    )

    assert result["gallery_images"] == 1
    assert (tmp_path / "gallery" / "a.jpg").is_file()
    assert (tmp_path / "gallery" / "contact-sheet.jpg").is_file()
