import json
from pathlib import Path

from openpyxl import load_workbook
from PIL import Image

from scripts.generate_lane_dataset_report import (
    REQUIRED_SHEETS,
    build_dataset_index_row,
    create_workbook,
    render_labeled_preview,
    select_representative_samples,
)


def _row(image_id: str, split: str, tier: str, source: str, eligible: bool = False) -> dict:
    return {
        "image_id": image_id,
        "image_path": f"images/{split}/{image_id}.jpg",
        "image_sha256": "a" * 64,
        "width": 96,
        "height": 54,
        "split": split,
        "proposed_split": split,
        "scene_cluster": f"scene-{split}",
        "provenance": {
            "source_id": f"source-{image_id}",
            "source_type": "real",
            "license_or_consent": "approved",
        },
        "annotation_status": "machine_provisional",
        "screening_status": "machine_approved",
        "markings": [
            {
                "marking_id": "lane-1",
                "polyline_px": [[20, 53], [45, 20]],
                "color": "white",
                "style": "solid",
                "review_status": "pending",
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": "group-1",
                "ego_relation": "left_boundary",
                "direction_role": "unknown",
            }
        ],
        "machine_annotation": {
            "human_verified": False,
            "quality_tier": tier,
            "training_eligible": eligible,
            "geometry_sources": [source],
            "matched_normalized_distances": [0.03] if source == "dual_model" else [],
        },
    }


def test_select_representative_samples_covers_available_non_test_tiers_and_splits() -> None:
    rows = [
        _row("train-high", "train", "high", "dual_model", True),
        _row("val-medium", "val", "medium", "primary_only", True),
        _row("test-low", "test", "low", "classical_fallback"),
        _row("train-unresolved", "train", "unresolved", "none"),
    ]

    selected = select_representative_samples(rows, limit=4)

    assert {row["machine_annotation"]["quality_tier"] for row in selected} == {"high", "medium", "unresolved"}
    assert {row["split"] for row in selected} == {"train", "val"}
    assert all(row["image_id"] != "test-low" for row in selected)


def test_dataset_index_never_claims_human_verification() -> None:
    indexed = build_dataset_index_row(_row("sample", "train", "high", "dual_model", True))

    assert indexed["release_class"] == "machine-reviewed/provisional"
    assert indexed["human_verified"] is False
    assert indexed["review_status"] == "pending"
    assert indexed["training_eligible"] is True


def test_preview_and_workbook_are_teacher_readable(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    row = _row("sample", "train", "high", "dual_model", True)
    image_path = data_root / row["image_path"]
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (96, 54), "gray").save(image_path)
    preview = tmp_path / "preview.jpg"

    render_labeled_preview(row, data_root=data_root, output_path=preview)

    with Image.open(preview) as rendered:
        assert rendered.width > rendered.height

    workbook_path = tmp_path / "report.xlsx"
    create_workbook(
        rows=[row],
        sample_rows=[row],
        preview_paths={row["image_id"]: preview},
        reports={
            "receipt": {"pass": True, "counts": {"train": 1, "val": 0, "test": 0}},
            "fusion": {
                "quality_tiers": {"high": 1, "medium": 0, "low": 0, "unresolved": 0},
                "training_eligible_images": 1,
                "training_eligible_counts_by_split": {"train": 1, "val": 0, "test": 0},
                "geometry_sources": {"dual_model": 1},
                "mean_matched_normalized_distance": 0.03,
            },
            "models": [],
            "validation": {"full_test_suite": 223, "status": "PASS"},
            "accuracy_audit": {
                "status": "PASS",
                "evaluated_rows": 1,
                "agent_visual_accepts": 1,
                "agent_visual_rejections": 0,
                "accuracy_claim": "No ground-truth accuracy claim.",
            },
        },
        output_path=workbook_path,
    )

    workbook = load_workbook(workbook_path, read_only=False)
    assert workbook.sheetnames == list(REQUIRED_SHEETS)
    assert workbook["Dataset Index"].max_row == 2
    overview_values = [cell.value for row_cells in workbook["Overview"] for cell in row_cells]
    assert "machine-reviewed/provisional" in overview_values
    assert "NOT HUMAN VERIFIED" in overview_values
    assert "Agent visual accepted" in overview_values
    validation_values = [cell.value for row_cells in workbook["Validation"] for cell in row_cells]
    assert "Independent geometry/pixel audit" in validation_values
    assert len(workbook["Sample Gallery"]._images) == 1
