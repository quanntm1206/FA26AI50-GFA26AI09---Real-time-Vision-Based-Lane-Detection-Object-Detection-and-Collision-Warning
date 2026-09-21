import json
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_lane_public_annotations import (
    AuditThresholds,
    audit_public_ensemble,
    evaluate_frame,
)


def _row(image_id: str, tier: str, points: list[list[float]], *, split: str = "train", promoted: bool = False) -> dict:
    machine_annotation = {
        "quality_tier": tier,
        "training_eligible": tier in {"high", "medium"},
        "human_verified": False,
        "legal_semantics_policy": "unknown-until-human-review",
        "clusters": [{"support": 3, "confidence": 0.8, "models": ["a", "b", "c"]}],
    }
    if promoted:
        machine_annotation["promotion_policy"] = "public-ensemble-consensus-improvement-v1"
        machine_annotation["previous_quality_tier"] = "low"
    return {
        "image_id": image_id,
        "image_path": f"images/{split}/{image_id}.jpg",
        "width": 100,
        "height": 80,
        "split": split,
        "proposed_split": split,
        "markings": [
            {
                "marking_id": "lane-01",
                "boundary_group_id": "group-01",
                "polyline_px": points,
                "color": "unknown",
                "style": "unknown",
                "review_status": "pending",
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": "group-01",
                "marking_ids": ["lane-01"],
                "ego_relation": "left_boundary",
                "ego_side_marking_id": "lane-01",
            }
        ],
        "machine_annotation": machine_annotation,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_lane_image(path: Path, points: list[list[float]], *, visible: bool) -> None:
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    if visible:
        cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (255, 255, 255), 5, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def test_evaluate_frame_accepts_supported_smooth_lane_and_rejects_blank_image() -> None:
    points = [[20, 79], [28, 60], [36, 40], [44, 20]]
    visible = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.polylines(visible, [np.asarray(points, dtype=np.int32)], False, (255, 255, 255), 5, cv2.LINE_AA)
    row = _row("visible", "medium", points, promoted=True)

    accepted = evaluate_frame(visible, row, AuditThresholds())
    rejected = evaluate_frame(np.zeros_like(visible), row, AuditThresholds())

    assert accepted["verdict"] == "accept"
    assert accepted["severe_flags"] == []
    assert rejected["verdict"] == "reject"
    assert "weak_photometric_support" in rejected["severe_flags"]


def test_evaluate_frame_rejects_edge_without_lane_marking_color() -> None:
    points = [[20, 79], [28, 60], [36, 40], [44, 20]]
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (100, 100, 100), 5, cv2.LINE_AA)

    result = evaluate_frame(image, _row("curb-like", "medium", points, promoted=True), AuditThresholds())

    assert result["verdict"] == "reject"
    assert "weak_photometric_support" in result["severe_flags"]


def test_evaluate_frame_rejects_crossing_lanes() -> None:
    first = [[10, 79], [50, 20]]
    second = [[90, 79], [40, 20]]
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.polylines(image, [np.asarray(first, dtype=np.int32)], False, (255, 255, 255), 5)
    cv2.polylines(image, [np.asarray(second, dtype=np.int32)], False, (255, 255, 255), 5)
    row = _row("crossing", "medium", first, promoted=True)
    row["markings"].append({**row["markings"][0], "marking_id": "lane-02", "polyline_px": second})

    result = evaluate_frame(image, row, AuditThresholds())

    assert result["verdict"] == "reject"
    assert "lane_crossing" in result["severe_flags"]


def test_audit_release_reverts_bad_promotions_downgrades_bad_existing_and_preserves_test(tmp_path: Path) -> None:
    points = [[20, 79], [28, 60], [36, 40], [44, 20]]
    source_rows = [
        _row("good-promotion", "low", points),
        _row("bad-promotion", "low", points),
        _row("bad-existing", "high", points),
        _row("sealed", "low", points, split="test"),
    ]
    candidate_rows = [
        _row("good-promotion", "medium", points, promoted=True),
        _row("bad-promotion", "medium", points, promoted=True),
        _row("bad-existing", "high", points),
        _row("sealed", "low", points, split="test"),
    ]
    source = tmp_path / "source.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    output = tmp_path / "release" / "manifest.jsonl"
    training = tmp_path / "release" / "trainval.jsonl"
    audit = tmp_path / "audit" / "audit.jsonl"
    queue = tmp_path / "audit" / "review.csv"
    report = tmp_path / "audit" / "report.json"
    gallery = tmp_path / "audit" / "gallery"
    _write_jsonl(source, source_rows)
    _write_jsonl(candidate, candidate_rows)
    _write_lane_image(tmp_path / candidate_rows[0]["image_path"], points, visible=True)
    _write_lane_image(tmp_path / candidate_rows[1]["image_path"], points, visible=False)
    _write_lane_image(tmp_path / candidate_rows[2]["image_path"], points, visible=False)

    result = audit_public_ensemble(
        source,
        candidate,
        data_root=tmp_path,
        output_path=output,
        training_output_path=training,
        audit_path=audit,
        review_queue_path=queue,
        report_path=report,
        gallery_dir=gallery,
    )

    rows = {row["image_id"]: row for row in map(json.loads, output.read_text(encoding="utf-8").splitlines())}
    safe_ids = {row["image_id"] for row in map(json.loads, training.read_text(encoding="utf-8").splitlines())}
    assert rows["good-promotion"]["machine_annotation"]["quality_tier"] == "medium"
    assert rows["bad-promotion"] == source_rows[1]
    assert rows["bad-existing"]["machine_annotation"]["quality_tier"] == "low"
    assert rows["bad-existing"]["machine_annotation"]["training_eligible"] is False
    assert rows["sealed"] == source_rows[3]
    assert safe_ids == {"good-promotion"}
    assert result["sealed_test_rows_changed"] == 0
    assert result["human_verified_true"] == 0
    assert result["accepted_promotions"] == 1
    assert result["reverted_promotions"] == 1
    assert result["downgraded_existing"] == 1
    assert list(gallery.glob("*.jpg"))


def test_manual_rejection_overrides_automatic_acceptance(tmp_path: Path) -> None:
    points = [[20, 79], [28, 60], [36, 40], [44, 20]]
    source_row = _row("manual-reject", "low", points)
    candidate_row = _row("manual-reject", "medium", points, promoted=True)
    source, candidate = tmp_path / "source.jsonl", tmp_path / "candidate.jsonl"
    _write_jsonl(source, [source_row])
    _write_jsonl(candidate, [candidate_row])
    _write_lane_image(tmp_path / candidate_row["image_path"], points, visible=True)
    decisions = tmp_path / "manual.json"
    decisions.write_text(json.dumps({"reject": ["manual-reject"]}), encoding="utf-8")

    result = audit_public_ensemble(
        source,
        candidate,
        data_root=tmp_path,
        output_path=tmp_path / "out.jsonl",
        training_output_path=tmp_path / "safe.jsonl",
        audit_path=tmp_path / "audit.jsonl",
        review_queue_path=tmp_path / "review.csv",
        report_path=tmp_path / "report.json",
        manual_decisions_path=decisions,
    )

    assert result["manual_rejections"] == 1
    assert result["accepted_promotions"] == 0


def test_agent_visual_acceptance_is_recorded_without_fabricating_human_review(tmp_path: Path) -> None:
    points = [[20, 79], [28, 60], [36, 40], [44, 20]]
    source_row = _row("visual-accept", "low", points)
    candidate_row = _row("visual-accept", "medium", points, promoted=True)
    source, candidate = tmp_path / "source.jsonl", tmp_path / "candidate.jsonl"
    _write_jsonl(source, [source_row])
    _write_jsonl(candidate, [candidate_row])
    _write_lane_image(tmp_path / candidate_row["image_path"], points, visible=True)
    decisions = tmp_path / "agent.json"
    decisions.write_text(
        json.dumps({"accept": ["visual-accept"], "reject": [], "human_verified": False}),
        encoding="utf-8",
    )

    result = audit_public_ensemble(
        source,
        candidate,
        data_root=tmp_path,
        output_path=tmp_path / "out.jsonl",
        training_output_path=tmp_path / "safe.jsonl",
        audit_path=tmp_path / "audit.jsonl",
        review_queue_path=tmp_path / "review.csv",
        report_path=tmp_path / "report.json",
        manual_decisions_path=decisions,
    )

    row = json.loads((tmp_path / "out.jsonl").read_text(encoding="utf-8"))
    metadata = row["machine_annotation"]["annotation_accuracy_audit"]
    assert result["agent_visual_accepts"] == 1
    assert metadata["agent_visual_verdict"] == "accept"
    assert metadata["human_verified"] is False
