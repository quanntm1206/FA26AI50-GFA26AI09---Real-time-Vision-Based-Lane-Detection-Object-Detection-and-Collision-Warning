import json
from pathlib import Path

import pytest

from scripts.evaluate_lane_legal_agreement import evaluate_lane_legal_agreement


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _frame(*, color: str = "white", style: str = "solid", x_offset: float = 0) -> dict:
    return {
        "image_id": "frame-1",
        "width": 1000,
        "height": 500,
        "split": "train",
        "annotation_status": "approved",
        "markings": [
            {
                "marking_id": "left-1",
                "boundary_group_id": "left",
                "polyline_px": [[100 + x_offset, 490], [150 + x_offset, 300], [200 + x_offset, 100]],
                "color": color,
                "style": style,
                "occluded": False,
                "truncated": False,
                "review_status": "approved",
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": "left",
                "marking_ids": ["left-1"],
                "multiplicity": "single",
                "ego_relation": "left_boundary",
                "ego_side_marking_id": "left-1",
                "direction_role": "same_direction_separator",
            }
        ],
    }


def test_agreement_passes_for_independent_identical_annotations(tmp_path: Path) -> None:
    primary = tmp_path / "primary.jsonl"
    review = tmp_path / "review.jsonl"
    _write(primary, [_frame()])
    _write(review, [_frame()])

    report = evaluate_lane_legal_agreement(primary, review, primary_id="human-a", reviewer_id="human-b")

    assert report["pass"] is True
    assert report["summary"]["matched_groups"] == 1
    assert report["summary"]["unmatched_groups"] == 0
    assert report["summary"]["reviewed_by_split"] == {"train": 1}
    assert report["reviewed_image_ids_by_split"] == {"train": ["frame-1"]}
    assert report["summary"]["mean_normalized_polyline_disagreement"] == 0
    assert all(value == 1 for value in report["semantic_kappa"].values())
    assert report["adjudication_queue"] == []


def test_agreement_rejects_same_person_for_both_roles(tmp_path: Path) -> None:
    primary = tmp_path / "primary.jsonl"
    review = tmp_path / "review.jsonl"
    _write(primary, [_frame()])
    _write(review, [_frame()])

    with pytest.raises(ValueError, match="different people"):
        evaluate_lane_legal_agreement(primary, review, primary_id="human-a", reviewer_id="human-a")


def test_agreement_queues_semantic_and_geometry_disagreements(tmp_path: Path) -> None:
    primary = tmp_path / "primary.jsonl"
    review = tmp_path / "review.jsonl"
    _write(primary, [_frame()])
    _write(review, [_frame(color="yellow", style="dashed", x_offset=80)])

    report = evaluate_lane_legal_agreement(primary, review, primary_id="human-a", reviewer_id="human-b")

    assert report["pass"] is False
    assert report["semantic_kappa"]["color"] == 0
    assert report["semantic_kappa"]["style"] == 0
    assert report["summary"]["mean_normalized_polyline_disagreement"] > 0.01
    assert any(item["reason"] == "semantic_disagreement" for item in report["adjudication_queue"])
    assert any(item["reason"] == "geometry_disagreement" for item in report["adjudication_queue"])


def test_agreement_fails_when_a_group_is_missing(tmp_path: Path) -> None:
    primary = tmp_path / "primary.jsonl"
    review = tmp_path / "review.jsonl"
    missing = _frame()
    missing["markings"] = []
    missing["boundary_groups"] = []
    _write(primary, [_frame()])
    _write(review, [missing])

    report = evaluate_lane_legal_agreement(primary, review, primary_id="human-a", reviewer_id="human-b")

    assert report["pass"] is False
    assert report["summary"]["unmatched_groups"] == 1
    assert any(item["reason"] == "unmatched_group" for item in report["adjudication_queue"])
