from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as WorksheetImage
from PIL import Image
import pytest

from scripts.generate_dataset_mentor_report import (
    REQUIRED_COLUMNS,
    REQUIRED_SHEETS,
    component_group,
    generate_mentor_report,
    load_catalog,
    select_component_previews,
)


def _create_catalog(path: Path, *, include_preview: bool = True) -> Path:
    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet_name in REQUIRED_SHEETS:
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(list(REQUIRED_COLUMNS[sheet_name]))

    workbook["00_Overview"].append(["Mentor overview evidence", "Canonical workbook value"])

    catalog = workbook["01_Dataset Catalog"]
    records = [
        {
            "dataset_id": "object-active-v1",
            "name": "Object Active",
            "version": "v1",
            "task": "object detection",
            "data_product_type": "official",
            "usage_status": "active",
            "owner": "Triết",
            "purpose": "Train detector",
            "planned_models": "YOLO",
            "planned_metrics": "mAP50-95",
            "training_role": "train",
            "evaluation_role": "val",
            "total_samples": 100,
            "file_count": 120,
            "size_bytes": 2048,
            "annotation_unit": "2D bbox",
            "label_summary": "car, person",
            "split_summary": "train=80; val=20",
            "validation_status": "PASS",
            "license_sharing": "private project access",
            "source_url": "https://example.com/object",
            "local_path": "canonical/object",
            "human_verified": None,
            "blocker": "none",
            "next_action": "train baseline",
            "last_verified": "2026-09-21",
            "evidence": "object-report.json",
        },
        {
            "dataset_id": "vietnam-lane-legal-machine-provisional-v1",
            "name": "Vietnam Lane Legal",
            "version": "v1",
            "task": "Vietnam lane legal semantics",
            "data_product_type": "derived",
            "usage_status": "provisional",
            "owner": "Quân",
            "purpose": "Explore lane geometry",
            "planned_models": "public lane ensemble",
            "planned_metrics": "structural validation only",
            "training_role": "exploratory",
            "evaluation_role": "none",
            "total_samples": 20,
            "file_count": 40,
            "size_bytes": 4096,
            "annotation_unit": "lane polyline",
            "label_summary": "lane geometry; legal semantics unknown",
            "split_summary": "train=20",
            "validation_status": "NOT HUMAN VERIFIED",
            "license_sharing": "private project access",
            "source_url": "https://example.com/lane",
            "local_path": "canonical/lane",
            "human_verified": False,
            "blocker": "zero reviewed validation images",
            "next_action": "named human review",
            "last_verified": "2026-09-21",
            "evidence": "lane-audit.json",
        },
    ]
    headers = list(REQUIRED_COLUMNS["01_Dataset Catalog"])
    for record in records:
        catalog.append([record.get(header) for header in headers])

    workbook["02_Split Summary"].append(
        ["object-active-v1", "train", 80, 80, 240, 0, False, "source-defined"]
    )
    workbook["03_Label Schema"].append(
        ["object-active-v1", "car", 0, "bbox_class", 200, "YOLO bbox", "road vehicle"]
    )
    workbook["05_Usage Plan"].append(
        [
            "object-active-v1",
            "Triết",
            "object detection",
            "Train detector",
            "YOLO",
            "mAP50-95",
            "train",
            "val",
        ]
    )
    workbook["06_Quality & Risks"].append(
        [
            "vietnam-lane-legal-machine-provisional-v1",
            "provisional",
            "not asserted",
            "no human-approved ground truth",
            "Vietnam domain shift",
            "private project access",
            "not human verified",
            "structural pass only",
            "legal semantics unknown",
            "zero reviewed validation images",
            "named human review",
            "lane-audit.json",
        ]
    )
    workbook["07_Provenance"].append(
        [
            "object-active-v1",
            "https://example.com/object",
            "canonical/object",
            "abc123",
            "object-report.json",
            "https://example.com/object",
            "private project access",
            "2026-09-21",
        ]
    )
    workbook["08_Data Dictionary"].append(["provisional", "Machine-derived; not human-approved."])

    gallery = workbook["04_Preview Gallery"]
    gallery.append(["object-active-v1", "train-1", "", "train", "bbox", "boxes=2"])
    gallery.append(["object-active-v1", "test-1", "", "test", "bbox", "sealed test"])
    if include_preview:
        image_path = path.with_suffix(".png")
        Image.new("RGB", (160, 90), "gray").save(image_path)
        image = WorksheetImage(str(image_path))
        image.anchor = "C2"
        gallery.add_image(image)

    workbook.save(path)
    return path


def _document_text(path: Path) -> str:
    from docx import Document

    document = Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def test_load_catalog_rejects_missing_sheet_and_required_column(tmp_path: Path) -> None:
    catalog_path = _create_catalog(tmp_path / "catalog.xlsx")
    workbook = load_workbook(catalog_path)
    del workbook["07_Provenance"]
    workbook.save(catalog_path)

    with pytest.raises(ValueError, match="07_Provenance"):
        load_catalog(catalog_path)

    catalog_path = _create_catalog(tmp_path / "catalog-columns.xlsx")
    workbook = load_workbook(catalog_path)
    workbook["01_Dataset Catalog"].delete_cols(1)
    workbook.save(catalog_path)

    with pytest.raises(ValueError, match="dataset_id"):
        load_catalog(catalog_path)


def test_component_grouping_is_deterministic() -> None:
    assert component_group("lane detection", "culane-official-v1") == "Lane"
    assert component_group("traffic-sign detection", "mtsd-v2") == "Object/Traffic Sign"
    assert component_group("object distance / detection", "kitti-object") == "Depth"
    assert component_group("tracking / temporal TTC", "kitti-tracking") == "Tracking"
    assert component_group("end-to-end integration", "integration-replay") == "Collision/Integration"


def test_preview_selection_excludes_test_and_limits_each_component(tmp_path: Path) -> None:
    catalog = load_catalog(_create_catalog(tmp_path / "catalog.xlsx"))

    selected = select_component_previews(catalog, per_component=1)

    assert [(preview.sample_id, preview.split) for preview in selected] == [("train-1", "train")]


def test_generate_report_contains_facts_images_links_and_qa(tmp_path: Path) -> None:
    catalog_path = _create_catalog(tmp_path / "catalog.xlsx")
    output_path = tmp_path / "mentor-report.docx"

    generate_mentor_report(
        catalog_xlsx=catalog_path,
        output_docx=output_path,
        catalog_url="https://docs.google.com/spreadsheets/d/catalog",
        lane_legal_url="https://docs.google.com/spreadsheets/d/lane",
        preview_per_component=2,
        presentation_minutes=15,
    )

    text = _document_text(output_path)
    assert output_path.is_file()
    assert "object-active-v1" in text
    assert "vietnam-lane-legal-machine-provisional-v1" in text
    assert "20" in text
    assert "zero reviewed validation images" in text
    assert "Mentor overview evidence" in text
    assert "không phải ground truth" in text
    assert "không công bố accuracy" in text
    assert "Câu hỏi phản biện" in text
    assert sum("Câu " in paragraph for paragraph in text.splitlines()) >= 12

    from docx import Document

    document = Document(output_path)
    assert len(document.inline_shapes) == 1
    relationship_targets = {relationship.target_ref for relationship in document.part.rels.values()}
    assert "https://docs.google.com/spreadsheets/d/catalog" in relationship_targets
    assert "https://docs.google.com/spreadsheets/d/lane" in relationship_targets
