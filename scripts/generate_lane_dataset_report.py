"""Generate a teacher-facing report and upload bundle for Lane Legal data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as WorksheetImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image as PilImage
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


REQUIRED_SHEETS = (
    "Overview",
    "Sample Gallery",
    "Dataset Index",
    "Quality Report",
    "Model Provenance",
    "Validation",
    "Data Dictionary",
)
TIER_ORDER = {"high": 0, "medium": 1, "low": 2, "unresolved": 3}
SOURCE_COLORS = {
    "dual_model": (34, 197, 94),
    "primary_only": (255, 153, 0),
    "review_only": (0, 200, 255),
    "classical_fallback": (0, 140, 255),
    "none": (140, 140, 140),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _geometry_sources(row: Mapping[str, Any]) -> list[str]:
    sources = row.get("machine_annotation", {}).get("geometry_sources", [])
    return sorted({str(source) for source in sources}) or ["none"]


def select_representative_samples(rows: Sequence[dict[str, Any]], limit: int = 40) -> list[dict[str, Any]]:
    ordered = sorted(
        (
            row
            for row in rows
            if row.get("split", row.get("proposed_split", "")) != "test"
        ),
        key=lambda row: (
            TIER_ORDER.get(row.get("machine_annotation", {}).get("quality_tier", "unresolved"), 99),
            row.get("split", row.get("proposed_split", "")),
            row.get("image_id", ""),
        ),
    )
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_first(predicate: Any) -> None:
        for candidate in ordered:
            image_id = candidate["image_id"]
            if image_id not in seen and predicate(candidate):
                selected.append(candidate)
                seen.add(image_id)
                return

    for tier in TIER_ORDER:
        add_first(lambda row, tier=tier: row.get("machine_annotation", {}).get("quality_tier") == tier)
    for split in ("train", "val"):
        add_first(lambda row, split=split: row.get("split", row.get("proposed_split")) == split)
    for source in ("dual_model", "primary_only", "review_only", "classical_fallback", "none"):
        add_first(lambda row, source=source: source in _geometry_sources(row))

    for candidate in ordered:
        if len(selected) >= limit:
            break
        if candidate["image_id"] not in seen:
            selected.append(candidate)
            seen.add(candidate["image_id"])
    return selected[:limit]


def build_dataset_index_row(row: Mapping[str, Any]) -> dict[str, Any]:
    annotation = row.get("machine_annotation", {})
    markings = row.get("markings", [])
    groups = row.get("boundary_groups", [])
    return {
        "image_id": row.get("image_id"),
        "split": row.get("split", row.get("proposed_split")),
        "image_path": row.get("image_path"),
        "labeled_preview": "",
        "source_id": row.get("provenance", {}).get("source_id"),
        "scene_cluster": row.get("scene_cluster"),
        "width": row.get("width"),
        "height": row.get("height"),
        "marking_count": len(markings),
        "lane_color_summary": ", ".join(sorted({str(item.get("color", "unknown")) for item in markings})),
        "lane_style_summary": ", ".join(sorted({str(item.get("style", "unknown")) for item in markings})),
        "ego_relation_summary": ", ".join(sorted({str(item.get("ego_relation", "unknown")) for item in groups})),
        "direction_role_summary": ", ".join(sorted({str(item.get("direction_role", "unknown")) for item in groups})),
        "quality_tier": annotation.get("quality_tier", "unresolved"),
        "training_eligible": bool(annotation.get("training_eligible", False)),
        "geometry_source": ", ".join(_geometry_sources(row)),
        "model_disagreement": ", ".join(str(value) for value in annotation.get("matched_normalized_distances", [])),
        "release_class": "machine-reviewed/provisional",
        "annotation_status": row.get("annotation_status", "machine_provisional"),
        "review_status": ", ".join(sorted({str(item.get("review_status", "pending")) for item in markings})) or "pending",
        "human_verified": False,
        "license_or_consent": row.get("provenance", {}).get("license_or_consent"),
        "image_sha256": row.get("image_sha256"),
        "notes": "Requires human review" if not annotation.get("training_eligible", False) else "Default training eligible",
    }


def _read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to decode image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix or ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError(f"unable to encode image: {path}")
    encoded.tofile(path)


def render_labeled_preview(
    row: Mapping[str, Any],
    *,
    data_root: str | Path,
    output_path: str | Path,
    panel_width: int = 640,
    panel_height: int = 360,
) -> Path:
    root = Path(data_root)
    output = Path(output_path)
    source = _read_image(root / str(row["image_path"]))
    raw = cv2.resize(source, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
    labeled = raw.copy()
    scale_x = panel_width / float(row["width"])
    scale_y = panel_height / float(row["height"])
    sources = row.get("machine_annotation", {}).get("geometry_sources", [])
    for index, marking in enumerate(row.get("markings", [])):
        geometry_source = str(sources[index]) if index < len(sources) else "none"
        rgb = SOURCE_COLORS.get(geometry_source, (255, 255, 255))
        bgr = (rgb[2], rgb[1], rgb[0])
        points = np.asarray(
            [[round(float(x) * scale_x), round(float(y) * scale_y)] for x, y in marking.get("polyline_px", [])],
            dtype=np.int32,
        )
        if len(points) >= 2:
            cv2.polylines(labeled, [points], False, bgr, 5, cv2.LINE_AA)
            cv2.putText(labeled, f"L{index + 1}:{geometry_source}", tuple(points[-1]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2, cv2.LINE_AA)
    if not row.get("markings"):
        cv2.putText(labeled, "NO MACHINE GEOMETRY", (35, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)

    header_height = 78
    canvas_image = np.full((panel_height + header_height, panel_width * 2, 3), 255, dtype=np.uint8)
    canvas_image[header_height:, :panel_width] = raw
    canvas_image[header_height:, panel_width:] = labeled
    tier = row.get("machine_annotation", {}).get("quality_tier", "unresolved")
    eligible = row.get("machine_annotation", {}).get("training_eligible", False)
    split = row.get("split", row.get("proposed_split", "unknown"))
    cv2.putText(canvas_image, "RAW IMAGE", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(canvas_image, "MACHINE LABEL", (panel_width + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(
        canvas_image,
        f"{row['image_id']} | split={split} | tier={tier} | training_eligible={str(eligible).lower()}",
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    _write_image(output, canvas_image)
    return output


def _style_sheet(sheet: Any, freeze: str = "A2") -> None:
    sheet.freeze_panes = freeze
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="0F766E")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.row_dimensions[1].height = 32
    for column in range(1, sheet.max_column + 1):
        values = [str(sheet.cell(row=row, column=column).value or "") for row in range(1, min(sheet.max_row, 100) + 1)]
        sheet.column_dimensions[get_column_letter(column)].width = min(max(max(map(len, values), default=8) + 2, 10), 42)


def create_workbook(
    *,
    rows: Sequence[dict[str, Any]],
    sample_rows: Sequence[dict[str, Any]],
    preview_paths: Mapping[str, Path],
    reports: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)
    sheets = {name: workbook.create_sheet(name) for name in REQUIRED_SHEETS}

    overview = sheets["Overview"]
    overview.append(["Vietnam Lane Legal Dataset", "Teacher Inspection Report"])
    overview.append(["Release class", "machine-reviewed/provisional"])
    overview.append(["Human review status", "NOT HUMAN VERIFIED"])
    overview.append(["Total images", len(rows)])
    for split, count in sorted(reports["receipt"].get("counts", {}).items()):
        overview.append([f"Images - {split}", count])
    overview.append(["Training-eligible images", reports["fusion"].get("training_eligible_images", 0)])
    for tier, count in reports["fusion"].get("quality_tiers", {}).items():
        overview.append([f"Quality tier - {tier}", count])
    accuracy_audit = reports.get("accuracy_audit", {})
    if accuracy_audit:
        overview.append(["Accuracy audit evaluated", accuracy_audit.get("evaluated_rows", 0)])
        overview.append(["Agent visual accepted", accuracy_audit.get("agent_visual_accepts", 0)])
        overview.append(["Agent visual rejected", accuracy_audit.get("agent_visual_rejections", 0)])
        overview.append(["Accuracy claim", accuracy_audit.get("accuracy_claim")])
    overview.append(["Provisional validator", "PASS" if reports["receipt"].get("pass") else "FAIL"])
    overview.append(
        [
            "Recommended use",
            "Use only the exported audited train/val subset; all other rows remain provisional or rejected.",
        ]
    )
    overview["A1"].font = Font(size=18, bold=True, color="FFFFFF")
    overview["B1"].font = Font(size=14, bold=True, color="FFFFFF")
    for cell in overview[1]:
        cell.fill = PatternFill("solid", fgColor="B91C1C")
    overview.column_dimensions["A"].width = 32
    overview.column_dimensions["B"].width = 78

    gallery = sheets["Sample Gallery"]
    gallery.append(["image_id", "raw_vs_labeled_preview", "split", "quality_tier", "geometry_source", "marking_count", "training_eligible", "notes"])
    for row_index, row in enumerate(sample_rows, 2):
        indexed = build_dataset_index_row(row)
        gallery.append(
            [
                indexed["image_id"],
                "",
                indexed["split"],
                indexed["quality_tier"],
                indexed["geometry_source"],
                indexed["marking_count"],
                indexed["training_eligible"],
                indexed["notes"],
            ]
        )
        preview = preview_paths.get(str(row["image_id"]))
        if preview and preview.is_file():
            image = WorksheetImage(str(preview))
            image.width = 430
            image.height = 148
            gallery.add_image(image, f"B{row_index}")
            gallery.row_dimensions[row_index].height = 116
    gallery.column_dimensions["B"].width = 62

    index_sheet = sheets["Dataset Index"]
    indexed_rows = [build_dataset_index_row(row) for row in rows]
    headers = list(indexed_rows[0]) if indexed_rows else list(build_dataset_index_row({}))
    index_sheet.append(headers)
    preview_ids = set(preview_paths)
    for indexed in indexed_rows:
        if indexed["image_id"] in preview_ids:
            indexed["labeled_preview"] = f"02_PREVIEW/raw_vs_labeled/{indexed['image_id']}.jpg"
        index_sheet.append([indexed.get(header) for header in headers])

    quality = sheets["Quality Report"]
    quality.append(["Metric", "Category", "Value"])
    for tier, count in reports["fusion"].get("quality_tiers", {}).items():
        quality.append(["Quality tier", tier, count])
    for source, count in reports["fusion"].get("geometry_sources", {}).items():
        quality.append(["Geometry source", source, count])
    for split, count in reports["fusion"].get("training_eligible_counts_by_split", {}).items():
        quality.append(["Training eligible", split, count])
    quality.append(["Agreement", "Mean matched normalized distance", reports["fusion"].get("mean_matched_normalized_distance")])
    if accuracy_audit:
        quality.append(["Accuracy audit", "Evaluated rows", accuracy_audit.get("evaluated_rows", 0)])
        quality.append(["Accuracy audit", "Agent visual accepts", accuracy_audit.get("agent_visual_accepts", 0)])
        quality.append(["Accuracy audit", "Agent visual rejections", accuracy_audit.get("agent_visual_rejections", 0)])
    quality.append(["Policy", "Low/unresolved", "Excluded from default training until human review"])

    provenance = sheets["Model Provenance"]
    provenance.append(["model_id", "role", "repository_revision", "checkpoint_sha256", "images", "images_with_lanes", "lanes", "fusion_included"])
    for model in reports.get("models", []):
        provenance.append(
            [
                model.get("model_id"),
                model.get("role"),
                model.get("repository_revision"),
                model.get("checkpoint_sha256"),
                model.get("images"),
                model.get("images_with_lanes"),
                model.get("lanes"),
                model.get("fusion_included", model.get("role") != "audit_only"),
            ]
        )

    validation = sheets["Validation"]
    validation.append(["Check", "Result", "Evidence"])
    validation.append(["Provisional release validator", "PASS" if reports["receipt"].get("pass") else "FAIL", "machine_provisional_release_receipt.json"])
    if accuracy_audit:
        validation.append(
            [
                "Independent geometry/pixel audit",
                accuracy_audit.get("status", "UNKNOWN"),
                "final_audit_report.json; agent_visual_decisions.json",
            ]
        )
    validation.append(["Human release gate", "BLOCKED", "No human agreement or review coverage"])
    validation.append(["Full automated test suite", reports.get("validation", {}).get("status", "UNKNOWN"), reports.get("validation", {}).get("full_test_suite")])
    validation.append(["Release class", "machine-reviewed/provisional", "human_verified=false"])

    dictionary = sheets["Data Dictionary"]
    dictionary.append(["Field", "Meaning"])
    definitions = {
        "quality_tier": "high/medium are default training candidates; low/unresolved require human review.",
        "training_eligible": "Whether the row is included in the conservative machine-generated training subset.",
        "geometry_source": "dual_model, primary_only, review_only, classical_fallback, or none.",
        "human_verified": "Always false for this provisional release.",
        "review_status": "Pending until a named human reviewer completes review.",
        "release_class": "machine-reviewed/provisional; not a human-approved dataset.",
        "model_disagreement": "Normalized lane distance for matched primary/reviewer predictions.",
        "image_sha256": "Content hash used to detect changed or missing source images.",
        "scene_cluster": "Grouping used to avoid closely related scenes leaking across splits.",
        "license_or_consent": "Recorded source-use approval state.",
    }
    for field, meaning in definitions.items():
        dictionary.append([field, meaning])

    for sheet in sheets.values():
        if sheet.title != "Overview":
            _style_sheet(sheet)
        for row_cells in sheet.iter_rows():
            for cell in row_cells:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    workbook.save(output)
    return output


def _pdf_font() -> str:
    candidates = [Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\segoeui.ttf")]
    for candidate in candidates:
        if candidate.is_file():
            name = "DatasetReportFont"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(candidate)))
            return name
    return "Helvetica"


def create_dataset_card_pdf(reports: Mapping[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    font = _pdf_font()
    document = canvas.Canvas(str(output), pagesize=A4)
    width, height = A4
    document.setFont(font, 20)
    document.drawString(45, height - 55, "Vietnam Lane Legal Dataset")
    document.setFillColorRGB(0.72, 0.05, 0.05)
    document.setFont(font, 14)
    document.drawString(45, height - 85, "MACHINE-REVIEWED / PROVISIONAL - NOT HUMAN VERIFIED")
    document.setFillColorRGB(0, 0, 0)
    lines = [
        ("Total images", str(sum(reports["receipt"].get("counts", {}).values()))),
        ("Split", json.dumps(reports["receipt"].get("counts", {}), ensure_ascii=False)),
        ("Training eligible", str(reports["fusion"].get("training_eligible_images", 0))),
        ("Quality tiers", json.dumps(reports["fusion"].get("quality_tiers", {}), ensure_ascii=False)),
        ("Geometry sources", json.dumps(reports["fusion"].get("geometry_sources", {}), ensure_ascii=False)),
        ("Provisional validation", "PASS" if reports["receipt"].get("pass") else "FAIL"),
        ("Human validation", "BLOCKED - reviewer evidence is missing"),
    ]
    y = height - 135
    document.setFont(font, 11)
    for label, value in lines:
        document.drawString(55, y, f"{label}: {value}")
        y -= 28
    document.setFont(font, 10)
    document.drawString(55, y - 10, "Recommended: use only high/medium rows for default training.")
    document.drawString(55, y - 30, "Low and unresolved rows must remain excluded until human review.")
    document.save()
    return output


def create_gallery_pdf(
    sample_rows: Sequence[dict[str, Any]], preview_paths: Mapping[str, Path], output_path: str | Path
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    page_size = landscape(A4)
    document = canvas.Canvas(str(output), pagesize=page_size)
    font = _pdf_font()
    page_width, page_height = page_size
    for index, row in enumerate(sample_rows):
        preview = preview_paths[str(row["image_id"])]
        with PilImage.open(preview) as image:
            ratio = min((page_width - 60) / image.width, (page_height - 100) / image.height)
            draw_width = image.width * ratio
            draw_height = image.height * ratio
        document.setFont(font, 12)
        document.drawString(30, page_height - 30, f"{index + 1}/{len(sample_rows)} - {row['image_id']}")
        document.drawImage(
            ImageReader(str(preview)),
            (page_width - draw_width) / 2,
            (page_height - draw_height) / 2 - 10,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
        )
        document.setFont(font, 9)
        tier = row.get("machine_annotation", {}).get("quality_tier", "unresolved")
        document.drawString(30, 18, f"tier={tier} | sources={'+'.join(_geometry_sources(row))} | human_verified=false")
        document.showPage()
    document.save()
    return output


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _inventory(root: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in {"SHA256SUMS.txt", "upload_manifest.json"}:
            entries.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return entries


def generate_report_bundle(
    *,
    manifest_path: Path,
    data_root: Path,
    artifact_root: Path,
    cvat_root: Path,
    output_root: Path,
    sample_limit: int = 40,
) -> dict[str, Any]:
    rows = _read_jsonl(manifest_path)
    fusion = _read_json(artifact_root / "machine_fusion_report.json")
    receipt = _read_json(artifact_root / "machine_provisional_release_receipt.json")
    workflow = _read_json(artifact_root / "workflow_status.json")
    models = []
    model_reports = [
        ("primary", "clrnet_predictions_report.json"),
        ("review", "ufld_predictions_report.json"),
        ("audit_only", "laneatt_predictions_report.json"),
    ]
    if (artifact_root / "ufldv2_curvelanes_predictions_report.json").is_file():
        model_reports.append(("review", "ufldv2_curvelanes_predictions_report.json"))
    for role, filename in model_reports:
        report = _read_json(artifact_root / filename)
        models.append(
            {
                **report["model"],
                "role": role,
                "images": report["images"],
                "images_with_lanes": report["images_with_lanes"],
                "lanes": report["lanes"],
                "fusion_included": report.get("fusion_included", role != "audit_only"),
            }
        )
    reports = {
        "receipt": receipt,
        "fusion": fusion,
        "models": models,
        "validation": workflow.get("tooling_validation", {}),
    }
    for filename in ("final_audit_report.json", "accuracy_audit_report.json"):
        accuracy_report = artifact_root / filename
        if accuracy_report.is_file():
            reports["accuracy_audit"] = _read_json(accuracy_report)
            break

    samples = select_representative_samples(rows, sample_limit)
    preview_dir = output_root / "02_PREVIEW" / "raw_vs_labeled"
    preview_paths: dict[str, Path] = {}
    for row in samples:
        preview = preview_dir / f"{row['image_id']}.jpg"
        render_labeled_preview(row, data_root=data_root, output_path=preview)
        preview_paths[row["image_id"]] = preview

    workbook = create_workbook(
        rows=rows,
        sample_rows=samples,
        preview_paths=preview_paths,
        reports=reports,
        output_path=output_root / "01_REPORT" / "Vietnam_Lane_Legal_Report.xlsx",
    )
    gallery = create_gallery_pdf(samples, preview_paths, output_root / "02_PREVIEW" / "Sample_Gallery.pdf")
    card = create_dataset_card_pdf(reports, output_root / "00_README" / "Dataset_Card.pdf")
    readme = output_root / "00_README" / "README_START_HERE.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(
        "# Vietnam Lane Legal Dataset\n\n"
        "> **MACHINE-REVIEWED / PROVISIONAL — NOT HUMAN VERIFIED**\n\n"
        "Open `Dataset_Card.pdf`, then `../01_REPORT/Vietnam_Lane_Legal_Report.xlsx`, then `../02_PREVIEW/Sample_Gallery.pdf`.\n\n"
        "Use only the manifest in `../04_TRAINING_ELIGIBLE/` for exploratory training. "
        "All other rows remain provisional/rejected, and named human review is still required.\n",
        encoding="utf-8",
    )

    manifest_dir = output_root / "03_MANIFESTS"
    _copy_file(manifest_path, manifest_dir / manifest_path.name)
    selected = manifest_path.parent / "selected_manifest.jsonl"
    if selected.is_file():
        _copy_file(selected, manifest_dir / selected.name)
    eligible_candidates = (
        manifest_path.parent / "lane_legal_machine_training_eligible_trainval.jsonl",
        manifest_path.parent / "lane_legal_machine_training_eligible.jsonl",
    )
    eligible = next((candidate for candidate in eligible_candidates if candidate.is_file()), None)
    if eligible is None:
        raise FileNotFoundError("training-eligible manifest is missing")
    _copy_file(eligible, output_root / "04_TRAINING_ELIGIBLE" / eligible.name)

    for source in cvat_root.rglob("*"):
        if source.is_file():
            _copy_file(source, output_root / "05_CVAT_PACKAGES" / source.relative_to(cvat_root))
    for source in artifact_root.glob("*.json"):
        _copy_file(source, output_root / "06_VALIDATION_AND_PROVENANCE" / source.name)

    entries = _inventory(output_root)
    (output_root / "upload_manifest.json").write_text(
        json.dumps(
            {
                "release_class": "machine-reviewed/provisional",
                "human_verified": False,
                "files": entries,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_root / "SHA256SUMS.txt").write_text(
        "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in entries), encoding="utf-8"
    )
    return {
        "output_root": str(output_root.resolve()),
        "workbook": str(workbook.resolve()),
        "gallery": str(gallery.resolve()),
        "dataset_card": str(card.resolve()),
        "images": len(rows),
        "samples": len(samples),
        "files": len(entries) + 2,
        "bytes": sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file()),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--cvat-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=40)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = generate_report_bundle(
        manifest_path=args.manifest,
        data_root=args.data_root,
        artifact_root=args.artifact_root,
        cvat_root=args.cvat_root,
        output_root=args.output_root,
        sample_limit=args.sample_limit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
