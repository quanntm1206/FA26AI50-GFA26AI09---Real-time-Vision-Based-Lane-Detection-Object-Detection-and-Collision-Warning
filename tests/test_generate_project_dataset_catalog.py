from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from PIL import Image

from scripts.generate_project_dataset_catalog import (
    EXPECTED_DATASET_IDS,
    REQUIRED_SHEETS,
    CatalogBundle,
    DatasetCatalogRecord,
    PreviewCandidate,
    create_catalog_workbook,
    render_preview_card,
    select_preview_candidates,
    validate_catalog,
    _manifest_stats,
)


def _record(dataset_id: str, *, status: str = "active") -> DatasetCatalogRecord:
    return DatasetCatalogRecord(
        dataset_id=dataset_id,
        name=dataset_id,
        version="v1",
        task="detection",
        data_product_type="official",
        usage_status=status,
        owner="Triết",
        purpose="test",
        planned_models="YOLOv10",
        planned_metrics="mAP50-95",
        training_role="train",
        evaluation_role="val",
        total_samples=1,
        file_count=1,
        size_bytes=10,
        annotation_unit="bbox",
        label_summary="car",
        split_summary="train=1",
        validation_status="PASS",
        license_sharing="private only",
        source_url="https://example.com",
        local_path="canonical/test",
        human_verified=None,
        blocker="none",
        next_action="none",
        last_verified="2026-09-21",
        evidence="report.json",
    )


def test_expected_registry_is_complete_and_unique() -> None:
    assert len(EXPECTED_DATASET_IDS) >= 18
    assert len(EXPECTED_DATASET_IDS) == len(set(EXPECTED_DATASET_IDS))
    assert {
        "bdd100k-detection-project-v1",
        "culane-official-v1",
        "kitti-depth-selection-v1",
        "vietnam-p121-synthetic-v2",
        "vietnam-lane-legal-machine-provisional-v1",
        "vietnam-lane-legal-training-eligible-v1",
        "vietnam-lane-legal-public-ensemble-audited-v1",
        "vietnam-lane-legal-audited-training-eligible-v1",
    }.issubset(EXPECTED_DATASET_IDS)


def test_manifest_stats_resolves_images_for_audited_lane_release(tmp_path: Path) -> None:
    custom = tmp_path / "staging" / "Vietnam_Lane_Legal_CUSTOM"
    release = custom / "public_ensemble_audited_v1"
    image = custom / "candidate_pool_v2_finalscreening" / "images" / "train" / "sample.jpg"
    release.mkdir(parents=True)
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image-bytes")
    manifest = release / "manifest.jsonl"
    manifest.write_text('{"image_path":"images/train/sample.jpg"}\n', encoding="utf-8")

    files, size = _manifest_stats(manifest, [{"image_path": "images/train/sample.jpg"}])

    assert files == 2
    assert size == manifest.stat().st_size + image.stat().st_size


def test_catalog_validation_rejects_duplicates_and_fabricated_human_review() -> None:
    valid = [_record(dataset_id) for dataset_id in EXPECTED_DATASET_IDS]
    validate_catalog(valid)

    duplicate = [*valid, valid[0]]
    try:
        validate_catalog(duplicate)
    except ValueError as error:
        assert "duplicate dataset_id" in str(error)
    else:
        raise AssertionError("duplicate catalog ID was accepted")

    provisional = _record("provisional", status="provisional")
    provisional.human_verified = True
    try:
        validate_catalog([provisional])
    except ValueError as error:
        assert "human_verified" in str(error)
    else:
        raise AssertionError("fabricated human verification was accepted")


def test_preview_selection_excludes_test_and_sealed_samples() -> None:
    candidates = [
        PreviewCandidate("d1", "train-1", "train", False, None, "metadata", "train"),
        PreviewCandidate("d1", "val-1", "val", False, None, "metadata", "val"),
        PreviewCandidate("d1", "test-1", "test", False, None, "metadata", "test"),
        PreviewCandidate("d1", "sealed-1", "val", True, None, "metadata", "sealed"),
    ]

    selected = select_preview_candidates(candidates, limit=12)

    assert [item.sample_id for item in selected] == ["train-1", "val-1"]


def test_preview_selection_balances_classes_when_available() -> None:
    candidates = [
        PreviewCandidate("d1", "car-1", "train", False, None, "bbox", "", boxes=((0, 0, 1, 1, "car"),)),
        PreviewCandidate("d1", "car-2", "train", False, None, "bbox", "", boxes=((0, 0, 1, 1, "car"),)),
        PreviewCandidate("d1", "bus-1", "train", False, None, "bbox", "", boxes=((0, 0, 1, 1, "bus"),)),
    ]

    selected = select_preview_candidates(candidates, limit=2)

    assert [item.sample_id for item in selected] == ["car-1", "bus-1"]


def test_preview_and_workbook_have_nine_teacher_facing_tabs(tmp_path: Path) -> None:
    source = tmp_path / "sample.jpg"
    Image.new("RGB", (160, 90), "gray").save(source)
    candidate = PreviewCandidate(
        dataset_id="d1",
        sample_id="sample-1",
        split="train",
        sealed=False,
        image_path=source,
        overlay_kind="bbox",
        metadata="class=car",
        boxes=((20.0, 15.0, 100.0, 75.0, "car"),),
    )
    preview = tmp_path / "preview.jpg"
    render_preview_card(candidate, preview)
    with Image.open(preview) as rendered:
        assert rendered.width > rendered.height

    record = _record("d1")
    bundle = CatalogBundle(
        records=[record],
        split_rows=[{"dataset_id": "d1", "split": "train", "samples": 1}],
        label_rows=[{"dataset_id": "d1", "label": "car", "instances": 1}],
        usage_rows=[{"dataset_id": "d1", "owner": "Triết"}],
        risk_rows=[{"dataset_id": "d1", "risk": "none"}],
        provenance_rows=[{"dataset_id": "d1", "evidence": "report.json"}],
        previews=[candidate],
    )
    workbook_path = tmp_path / "catalog.xlsx"

    create_catalog_workbook(
        bundle,
        preview_paths={("d1", "sample-1"): preview},
        output_path=workbook_path,
        lane_detail_sheet_url="https://example.com/lane-sheet",
    )

    workbook = load_workbook(workbook_path, read_only=False)
    assert workbook.sheetnames == list(REQUIRED_SHEETS)
    assert workbook["01_Dataset Catalog"].max_row == 2
    catalog_headers = [cell.value for cell in workbook["01_Dataset Catalog"][1]]
    source_column = catalog_headers.index("source_url") + 1
    assert workbook["01_Dataset Catalog"].cell(2, source_column).hyperlink.target == "https://example.com"
    assert workbook["04_Preview Gallery"].max_row == 2
    assert len(workbook["04_Preview Gallery"]._images) == 1
    overview_values = [cell.value for row in workbook["00_Overview"] for cell in row]
    assert "FA26AI71 - Dataset Catalog & Readiness" in overview_values
    assert "task: detection" in overview_values
    lane_link = next(
        row[1]
        for row in workbook["00_Overview"].iter_rows()
        if row[0].value == "Lane Legal detail"
    )
    assert lane_link.hyperlink.target == "https://example.com/lane-sheet"


def test_preview_overlay_respects_letterbox_offset(tmp_path: Path) -> None:
    source = tmp_path / "square.jpg"
    Image.new("RGB", (100, 100), "white").save(source)
    candidate = PreviewCandidate(
        dataset_id="d1",
        sample_id="square",
        split="train",
        sealed=False,
        image_path=source,
        overlay_kind="bbox",
        metadata="letterbox",
        boxes=((0.0, 10.0, 99.0, 90.0, "edge"),),
    )
    preview = render_preview_card(candidate, tmp_path / "letterbox.jpg")

    rendered = np.asarray(Image.open(preview).convert("RGB"))
    expected_left_edge = rendered[120:250, 582:590]
    green_signal = expected_left_edge[:, :, 1].astype(int) - expected_left_edge[:, :, 0].astype(int)
    assert green_signal.max() > 50


def test_preview_renderers_cover_lane_tracking_depth_and_missing_payload(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    depth = tmp_path / "depth.png"
    Image.new("RGB", (120, 80), "gray").save(source)
    depth_values = np.tile(np.arange(120, dtype=np.uint16), (80, 1)) * 100
    Image.fromarray(depth_values).save(depth)
    candidates = [
        PreviewCandidate("lane", "lane-1", "train", False, source, "polyline", "lane", polylines=(((10, 75), (60, 20)),)),
        PreviewCandidate("track", "track-1", "val", False, source, "bbox", "track", boxes=((10, 10, 80, 60, "car#7"),)),
        PreviewCandidate("depth", "depth-1", "val", False, source, "depth", "depth", aux_path=depth),
        PreviewCandidate("missing", "missing-1", "train", False, None, "metadata", "payload absent"),
    ]

    for candidate in candidates:
        output = render_preview_card(candidate, tmp_path / f"{candidate.dataset_id}.jpg")
        with Image.open(output) as rendered:
            assert rendered.size == (960, 363)


def test_preview_paths_are_scoped_by_dataset_id(tmp_path: Path) -> None:
    preview_a = tmp_path / "a.jpg"
    preview_b = tmp_path / "b.jpg"
    Image.new("RGB", (20, 20), "red").save(preview_a)
    Image.new("RGB", (20, 20), "blue").save(preview_b)
    candidates = [
        PreviewCandidate("d1", "same-id", "train", False, None, "metadata", "a"),
        PreviewCandidate("d2", "same-id", "train", False, None, "metadata", "b"),
    ]
    bundle = CatalogBundle(
        records=[_record("d1"), _record("d2")],
        split_rows=[],
        label_rows=[],
        usage_rows=[],
        risk_rows=[],
        provenance_rows=[],
        previews=candidates,
    )
    workbook_path = tmp_path / "catalog.xlsx"

    create_catalog_workbook(
        bundle,
        preview_paths={("d1", "same-id"): preview_a, ("d2", "same-id"): preview_b},
        output_path=workbook_path,
        lane_detail_sheet_url="https://example.com/lane-sheet",
    )

    workbook = load_workbook(workbook_path, read_only=False)
    assert len(workbook["04_Preview Gallery"]._images) == 2
