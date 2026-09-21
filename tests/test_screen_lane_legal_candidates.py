import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.screen_lane_legal_candidates import export_screening_csv, finalize_screened_manifest


def _manifest(path: Path) -> None:
    rows = [
        {
            "image_id": "train-1",
            "image_path": "images/train/a.jpg",
            "source_member": "a.jpg",
            "proposed_split": "train",
            "scene_cluster": "scene-a",
            "screening_status": "pending",
            "annotation_status": "pending",
            "selection": {
                "lane_visibility_score": 4.2,
                "coverage_estimate": {"white_ratio": 0.1, "yellow_ratio": 0.0},
            },
        },
        {
            "image_id": "val-1",
            "image_path": "images/val/b.jpg",
            "source_member": "b.jpg",
            "proposed_split": "val",
            "scene_cluster": "scene-b",
            "screening_status": "pending",
            "annotation_status": "pending",
            "selection": {
                "lane_visibility_score": 3.8,
                "coverage_estimate": {"white_ratio": 0.0, "yellow_ratio": 0.08},
            },
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_export_screening_csv_never_auto_approves(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    output = tmp_path / "screening.csv"
    _manifest(manifest)

    report = export_screening_csv(manifest, output)

    rows = list(csv.DictReader(output.open(encoding="utf-8-sig")))
    assert report["status"] == "PENDING_HUMAN_REVIEW"
    assert len(rows) == 2
    assert {row["human_decision"] for row in rows} == {""}
    assert rows[0]["lane_visibility_score"] == "4.2"


def test_export_can_create_paged_human_review_contact_sheets(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    output = tmp_path / "screening.csv"
    _manifest(manifest)
    for relative in ("images/train/a.jpg", "images/val/b.jpg"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (160, 90), "gray").save(path)

    report = export_screening_csv(manifest, output, contact_sheet_dir=tmp_path / "review_sheets", page_size=1)

    assert report["contact_sheet_pages"] == 2
    assert len(list((tmp_path / "review_sheets").glob("*.jpg"))) == 2


def test_finalize_requires_human_reviewer_and_exact_targets(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    screening = tmp_path / "screening.csv"
    _manifest(manifest)
    export_screening_csv(manifest, screening)
    rows = list(csv.DictReader(screening.open(encoding="utf-8-sig")))
    rows[0]["human_decision"] = "approved"
    with screening.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="reviewer_id"):
        finalize_screened_manifest(
            manifest,
            screening,
            tmp_path / "final.jsonl",
            target_counts={"train": 1, "val": 1, "test": 0},
        )


def test_finalize_writes_only_human_approved_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    screening = tmp_path / "screening.csv"
    output = tmp_path / "final.jsonl"
    _manifest(manifest)
    export_screening_csv(manifest, screening)
    rows = list(csv.DictReader(screening.open(encoding="utf-8-sig")))
    for row in rows:
        row["human_decision"] = "approved"
        row["reviewer_id"] = "reviewer-1"
    with screening.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = finalize_screened_manifest(
        manifest,
        screening,
        output,
        target_counts={"train": 1, "val": 1, "test": 0},
    )

    final_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["status"] == "READY_FOR_ANNOTATION"
    assert report["approved_counts"] == {"test": 0, "train": 1, "val": 1}
    assert all(row["screening_status"] == "approved" for row in final_rows)
    assert all(row["annotation_status"] == "pending" for row in final_rows)
