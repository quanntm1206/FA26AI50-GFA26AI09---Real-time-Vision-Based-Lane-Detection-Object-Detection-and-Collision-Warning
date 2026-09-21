"""Generate a mentor-facing DOCX report from the canonical dataset catalog."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from docx import Document
from docx.document import Document as DocumentType
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Inches, Pt, RGBColor
from openpyxl import load_workbook


REQUIRED_SHEETS = (
    "00_Overview",
    "01_Dataset Catalog",
    "02_Split Summary",
    "03_Label Schema",
    "04_Preview Gallery",
    "05_Usage Plan",
    "06_Quality & Risks",
    "07_Provenance",
    "08_Data Dictionary",
)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "00_Overview": (),
    "01_Dataset Catalog": (
        "dataset_id",
        "name",
        "version",
        "task",
        "data_product_type",
        "usage_status",
        "owner",
        "purpose",
        "planned_models",
        "planned_metrics",
        "training_role",
        "evaluation_role",
        "total_samples",
        "file_count",
        "size_bytes",
        "annotation_unit",
        "label_summary",
        "split_summary",
        "validation_status",
        "license_sharing",
        "source_url",
        "local_path",
        "human_verified",
        "blocker",
        "next_action",
        "last_verified",
        "evidence",
    ),
    "02_Split Summary": (
        "dataset_id",
        "split",
        "samples",
        "labeled_samples",
        "instances",
        "excluded_samples",
        "sealed",
        "split_origin",
    ),
    "03_Label Schema": (
        "dataset_id",
        "label",
        "label_id",
        "label_type",
        "instances",
        "annotation_format",
        "meaning",
    ),
    "04_Preview Gallery": (
        "dataset_id",
        "sample_id",
        "preview",
        "split",
        "overlay_kind",
        "metadata",
    ),
    "05_Usage Plan": (
        "dataset_id",
        "owner",
        "component",
        "purpose",
        "planned_models",
        "planned_metrics",
        "training_role",
        "evaluation_role",
    ),
    "06_Quality & Risks": (
        "dataset_id",
        "usage_status",
        "leakage_or_duplicates",
        "missing_labels_or_ground_truth",
        "domain_shift",
        "license_or_sharing",
        "human_review_status",
        "validation_result",
        "risk_or_gap",
        "blocker",
        "next_action",
        "evidence",
    ),
    "07_Provenance": (
        "dataset_id",
        "official_source",
        "canonical_or_staging_path",
        "artifact_sha256",
        "manifest_or_report",
        "citation_or_source",
        "license_or_sharing_evidence",
        "last_verified",
    ),
    "08_Data Dictionary": ("field", "meaning"),
}

VALID_STATUSES = {
    "active",
    "limited-use",
    "evaluation-only",
    "provisional",
    "pending",
    "rejected",
    "superseded",
}

COMPONENT_ORDER = (
    "Lane",
    "Object/Traffic Sign",
    "Depth",
    "Tracking",
    "Collision/Integration",
)


@dataclass(frozen=True)
class PreviewAsset:
    dataset_id: str
    sample_id: str
    split: str
    overlay_kind: str
    metadata: str
    image_bytes: bytes | None


@dataclass(frozen=True)
class CatalogData:
    source_path: Path
    rows: Mapping[str, tuple[dict[str, Any], ...]]
    overview_rows: tuple[tuple[Any, ...], ...]
    previews: tuple[PreviewAsset, ...]

    @property
    def catalog_rows(self) -> tuple[dict[str, Any], ...]:
        return self.rows["01_Dataset Catalog"]


def _headers(sheet: Any) -> list[str]:
    return [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]


def _sheet_rows(sheet: Any, headers: Sequence[str]) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for cells in sheet.iter_rows(min_row=2, max_col=len(headers), values_only=True):
        if not any(value is not None for value in cells):
            continue
        rows.append(dict(zip(headers, cells)))
    return tuple(rows)


def _image_bytes_by_row(sheet: Any) -> dict[int, bytes]:
    result: dict[int, bytes] = {}
    for image in sheet._images:
        anchor = getattr(image, "anchor", None)
        marker = getattr(anchor, "_from", None)
        if marker is None:
            continue
        result[marker.row + 1] = image._data()
    return result


def load_catalog(path: str | Path) -> CatalogData:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Catalog workbook not found: {source}")

    workbook = load_workbook(source, data_only=True, read_only=False)
    missing_sheets = [name for name in REQUIRED_SHEETS if name not in workbook.sheetnames]
    if missing_sheets:
        raise ValueError(f"Catalog workbook is missing required sheets: {', '.join(missing_sheets)}")

    rows: dict[str, tuple[dict[str, Any], ...]] = {}
    for sheet_name, required in REQUIRED_COLUMNS.items():
        if not required:
            continue
        sheet = workbook[sheet_name]
        headers = _headers(sheet)
        missing_columns = [column for column in required if column not in headers]
        if missing_columns:
            raise ValueError(
                f"Sheet {sheet_name!r} is missing required columns: {', '.join(missing_columns)}"
            )
        rows[sheet_name] = _sheet_rows(sheet, headers)

    catalog_rows = rows["01_Dataset Catalog"]
    dataset_ids = [str(row["dataset_id"]) for row in catalog_rows]
    duplicates = sorted(dataset_id for dataset_id, count in Counter(dataset_ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"Catalog contains duplicate dataset_id values: {', '.join(duplicates)}")
    invalid_statuses = sorted(
        {str(row["usage_status"]) for row in catalog_rows} - VALID_STATUSES
    )
    if invalid_statuses:
        raise ValueError(f"Catalog contains invalid usage_status values: {', '.join(invalid_statuses)}")

    gallery = workbook["04_Preview Gallery"]
    gallery_headers = _headers(gallery)
    image_bytes = _image_bytes_by_row(gallery)
    previews: list[PreviewAsset] = []
    for row_number, cells in enumerate(
        gallery.iter_rows(min_row=2, max_col=len(gallery_headers), values_only=True), start=2
    ):
        if not any(value is not None for value in cells):
            continue
        row = dict(zip(gallery_headers, cells))
        previews.append(
            PreviewAsset(
                dataset_id=str(row.get("dataset_id") or ""),
                sample_id=str(row.get("sample_id") or ""),
                split=str(row.get("split") or ""),
                overlay_kind=str(row.get("overlay_kind") or ""),
                metadata=str(row.get("metadata") or ""),
                image_bytes=image_bytes.get(row_number),
            )
        )

    overview = workbook["00_Overview"]
    overview_rows = tuple(
        tuple(cell.value for cell in row)
        for row in overview.iter_rows()
        if any(cell.value is not None for cell in row)
    )
    workbook.close()
    return CatalogData(source, rows, overview_rows, tuple(previews))


def component_group(task: str, dataset_id: str) -> str:
    text = f"{task} {dataset_id}".lower()
    if any(token in text for token in ("collision", "integration", "replay", "ccd")):
        return "Collision/Integration"
    if any(token in text for token in ("tracking", "temporal ttc")):
        return "Tracking"
    if any(token in text for token in ("depth", "distance")):
        return "Depth"
    if "lane" in text:
        return "Lane"
    return "Object/Traffic Sign"


def _records_by_id(catalog: CatalogData) -> dict[str, dict[str, Any]]:
    return {str(row["dataset_id"]): row for row in catalog.catalog_rows}


def select_component_previews(
    catalog: CatalogData, *, per_component: int = 2
) -> list[PreviewAsset]:
    if per_component < 0:
        raise ValueError("preview_per_component must be >= 0")
    if per_component == 0:
        return []

    records = _records_by_id(catalog)
    candidates: dict[str, list[PreviewAsset]] = defaultdict(list)
    for preview in catalog.previews:
        if preview.split.strip().lower() not in {"train", "val", "validation"}:
            continue
        record = records.get(preview.dataset_id)
        if not record:
            continue
        group = component_group(str(record.get("task") or ""), preview.dataset_id)
        candidates[group].append(preview)

    selected: list[PreviewAsset] = []
    for group in COMPONENT_ORDER:
        ordered = sorted(
            candidates[group],
            key=lambda item: (item.image_bytes is None, item.dataset_id, item.sample_id),
        )
        group_selected: list[PreviewAsset] = []
        used_datasets: set[str] = set()
        for preview in ordered:
            if preview.dataset_id in used_datasets:
                continue
            group_selected.append(preview)
            used_datasets.add(preview.dataset_id)
            if len(group_selected) == per_component:
                break
        if len(group_selected) < per_component:
            for preview in ordered:
                if preview in group_selected:
                    continue
                group_selected.append(preview)
                if len(group_selected) == per_component:
                    break
        selected.extend(group_selected)
    return selected


def _display(value: Any) -> str:
    if value is None or value == "":
        return "Chưa có evidence trong catalog"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _format_bytes(value: Any) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return _display(value)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    unit = units[0]
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            break
        size /= 1024
    return f"{size:,.2f} {unit}"


def _add_hyperlink(paragraph: Any, text: str, url: str) -> None:
    relationship_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(color)
    properties.append(underline)
    run.append(properties)
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.append(text_element)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _add_page_number(paragraph: Any) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    run._r.extend((field_begin, instruction, field_end))


def _configure_document(document: DocumentType) -> None:
    section = document.sections[0]
    section.top_margin = Cm(1.7)
    section.bottom_margin = Cm(1.7)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)
    for style_name, size, color in (
        ("Title", 24, "0F4C5C"),
        ("Heading 1", 17, "0F766E"),
        ("Heading 2", 13, "B45309"),
        ("Heading 3", 11, "334155"),
    ):
        style = document.styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
    header = section.header.paragraphs[0]
    header.text = "FA26AI71 | Dataset Catalog & Readiness"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.runs[0].font.size = Pt(8)
    _add_page_number(section.footer.paragraphs[0])


def _add_title_page(
    document: DocumentType,
    *,
    catalog: CatalogData,
    catalog_url: str,
    lane_legal_url: str,
    presentation_minutes: int,
) -> None:
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("FA26AI71\nDataset Mentor Report")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Dataset Catalog, Readiness, Quality & Technical Defense").bold = True
    document.add_paragraph()
    metadata = document.add_table(rows=0, cols=2)
    metadata.style = "Table Grid"
    entries = (
        ("Nguồn canonical", str(catalog.source_path.resolve())),
        ("Data product", str(len(catalog.catalog_rows))),
        ("Thời lượng trình bày", f"{presentation_minutes} phút"),
        ("Ngày tạo", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")),
        ("Ngôn ngữ", "Tiếng Việt; technical identifiers giữ nguyên English"),
    )
    for key, value in entries:
        cells = metadata.add_row().cells
        cells[0].text = key
        cells[1].text = value
    document.add_paragraph()
    paragraph = document.add_paragraph("Google Sheet master: ")
    _add_hyperlink(paragraph, catalog_url, catalog_url)
    paragraph = document.add_paragraph("Vietnam Lane Legal detail: ")
    _add_hyperlink(paragraph, lane_legal_url, lane_legal_url)
    notice = document.add_paragraph()
    notice.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = notice.add_run(
        "Báo cáo này chỉ diễn giải evidence trong workbook; không tự tạo reviewer, license, ground truth hoặc model accuracy."
    )
    run.bold = True
    run.font.color.rgb = RGBColor(185, 28, 28)
    document.add_page_break()


def _add_contents(document: DocumentType) -> None:
    document.add_heading("Nội dung", level=1)
    items = (
        "1. Cách sử dụng báo cáo",
        "2. Kịch bản thuyết trình 10–15 phút",
        "3. Tổng quan readiness và phân công",
        "4. Phân tích theo component",
        "5. Vietnam Lane Legal technical deep dive",
        "6. Preview annotation",
        "7. Quality, risks và next actions",
        "8. Phụ lục kỹ thuật đầy đủ",
        "9. Câu hỏi phản biện và trả lời gợi ý",
    )
    for item in items:
        document.add_paragraph(item, style="List Number")
    document.add_heading("Cách sử dụng báo cáo", level=1)
    document.add_paragraph(
        "Phần 2 là lời thoại có thể đọc hoặc điều chỉnh khi báo cáo. Các phần sau là evidence kỹ thuật để mở khi mentor hỏi sâu. "
        "Mọi count, status, split, label, license, blocker và next action đều lấy từ workbook canonical."
    )


def _status_summary(records: Iterable[Mapping[str, Any]]) -> str:
    counts = Counter(str(record.get("usage_status")) for record in records)
    return ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))


def _add_presentation_script(
    document: DocumentType, catalog: CatalogData, presentation_minutes: int
) -> None:
    records = catalog.catalog_rows
    total_bytes = sum(int(record.get("size_bytes") or 0) for record in records)
    owners = Counter(str(record.get("owner") or "Unassigned") for record in records)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[component_group(str(record.get("task") or ""), str(record["dataset_id"]))].append(record)

    document.add_heading(f"Kịch bản thuyết trình ({presentation_minutes} phút)", level=1)
    document.add_heading("Mở đầu | khoảng 1 phút", level=2)
    document.add_paragraph(
        "Thưa thầy/cô, phần này trình bày toàn bộ nền dữ liệu đang được nhóm sử dụng hoặc đã audit cho đồ án FA26AI71. "
        "Mục tiêu không chỉ là liệt kê dataset, mà là chứng minh dataset phục vụ component nào, có label gì, được chia split ra sao, "
        "đã sẵn sàng đến mức nào và rủi ro nào còn phải đóng trước khi báo cáo kết quả model."
    )

    document.add_heading("Bức tranh tổng thể | khoảng 2 phút", level=2)
    document.add_paragraph(
        f"Catalog hiện có {len(records)} data product/version. Tổng dung lượng tham chiếu theo từng data product là "
        f"{_format_bytes(total_bytes)}; con số này có thể gồm payload được tham chiếu lại giữa source và derived product nên không được diễn giải "
        f"như dung lượng unique. Phân bố trạng thái là: {_status_summary(records)}."
    )
    document.add_paragraph(
        "Phân công theo số data product được ghi trong catalog: "
        + "; ".join(f"{owner}: {count}" for owner, count in sorted(owners.items()))
        + "."
    )

    document.add_heading("Các component dữ liệu | khoảng 5 phút", level=2)
    for group in COMPONENT_ORDER:
        group_records = groups[group]
        if not group_records:
            continue
        names = ", ".join(str(record["dataset_id"]) for record in group_records)
        document.add_heading(group, level=3)
        document.add_paragraph(
            f"Nhóm {group} có {len(group_records)} data product: {names}. "
            f"Trạng thái hiện tại: {_status_summary(group_records)}."
        )
        for record in group_records:
            document.add_paragraph(
                f"{record['dataset_id']}: purpose={_display(record.get('purpose'))}; "
                f"samples={_display(record.get('total_samples'))}; annotation={_display(record.get('annotation_unit'))}; "
                f"split={_display(record.get('split_summary'))}; validation={_display(record.get('validation_status'))}; "
                f"blocker={_display(record.get('blocker'))}.",
                style="List Bullet",
            )

    document.add_heading("Vietnam Lane Legal | khoảng 3 phút", level=2)
    lane_records = [
        record for record in records if "vietnam-lane-legal" in str(record["dataset_id"]).lower()
    ]
    document.add_paragraph(
        f"Nhánh Vietnam Lane Legal có {len(lane_records)} data product/version để giữ rõ lịch sử candidate, machine-provisional, "
        "audit và training eligibility. Việc tách version phản ánh thay đổi membership hoặc ý nghĩa sử dụng, không phải format export."
    )
    for record in lane_records:
        document.add_paragraph(
            f"{record['dataset_id']}: status={record['usage_status']}; total_samples={record['total_samples']}; "
            f"split={record['split_summary']}; validation={record['validation_status']}; human_verified={_display(record['human_verified'])}; "
            f"next_action={record['next_action']}.",
            style="List Bullet",
        )
    warning = document.add_paragraph()
    warning.add_run("Kết luận bắt buộc: ").bold = True
    warning.add_run(
        "machine/agent-reviewed annotation không phải ground truth. Khi chưa có validation set được người có tên review, nhóm không công bố accuracy cho Vietnam Lane Legal."
    )

    document.add_heading("Quality, risk và kết luận | khoảng 2–3 phút", level=2)
    document.add_paragraph(
        "Các gate chính cần giữ là: không train từ excluded/unlabeled sample như background; không preview sealed test; "
        "không trộn source-defined test vào split tự tạo; kiểm tra license trước khi chia sẻ; và chỉ dùng human_verified=true khi có evidence người thật."
    )
    document.add_paragraph(
        "Sau buổi báo cáo, ưu tiên là đóng các blocker được ghi ở cột next_action, đặc biệt là named human review, validation split thật cho Lane Legal, "
        "và xác nhận license/sharing cho các nguồn chưa rõ. Nhóm xin mentor đánh giá protocol này trước khi dùng dataset để đưa ra claim về model."
    )


def _add_readiness(document: DocumentType, catalog: CatalogData) -> None:
    records = catalog.catalog_rows
    document.add_heading("Tổng quan readiness và phân công", level=1)
    table = document.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    headers = ("Owner", "Data products", "Statuses", "Components")
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    by_owner: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_owner[str(record.get("owner") or "Unassigned")].append(record)
    for owner, owner_records in sorted(by_owner.items()):
        cells = table.add_row().cells
        cells[0].text = owner
        cells[1].text = str(len(owner_records))
        cells[2].text = _status_summary(owner_records)
        cells[3].text = ", ".join(
            sorted(
                {
                    component_group(str(record.get("task") or ""), str(record["dataset_id"]))
                    for record in owner_records
                }
            )
        )
    document.add_paragraph(
        "Readiness được biểu diễn bằng status và evidence cụ thể, không dùng một điểm tổng hợp dễ gây hiểu nhầm. "
        "Các derived product có thể tham chiếu cùng payload, vì vậy không cộng count để suy ra số ảnh unique."
    )


def _add_component_analysis(document: DocumentType, catalog: CatalogData) -> None:
    document.add_heading("Phân tích theo component", level=1)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in catalog.catalog_rows:
        groups[component_group(str(record.get("task") or ""), str(record["dataset_id"]))].append(record)
    for group in COMPONENT_ORDER:
        document.add_heading(group, level=2)
        records = groups[group]
        if not records:
            document.add_paragraph("Không có data product trong catalog hiện tại.")
            continue
        for record in records:
            document.add_heading(str(record["dataset_id"]), level=3)
            document.add_paragraph(
                f"{record['name']} ({record['version']}) | status={record['usage_status']} | owner={record['owner']}"
            )
            document.add_paragraph(
                f"Purpose: {record['purpose']} Model plan: {record['planned_models']} Metric plan: {record['planned_metrics']}"
            )
            document.add_paragraph(
                f"Training role: {record['training_role']} Evaluation role: {record['evaluation_role']} "
                f"Validation: {record['validation_status']}"
            )
            document.add_paragraph(
                f"Blocker: {record['blocker']} Next action: {record['next_action']}"
            )


def _add_lane_deep_dive(document: DocumentType, catalog: CatalogData) -> None:
    document.add_heading("Vietnam Lane Legal technical deep dive", level=1)
    lane_records = [
        row for row in catalog.catalog_rows if "vietnam-lane-legal" in str(row["dataset_id"]).lower()
    ]
    if not lane_records:
        document.add_paragraph("Catalog không có Vietnam Lane Legal data product.")
        return
    for record in lane_records:
        document.add_heading(str(record["dataset_id"]), level=2)
        fields = (
            "usage_status",
            "total_samples",
            "split_summary",
            "annotation_unit",
            "label_summary",
            "validation_status",
            "human_verified",
            "license_sharing",
            "blocker",
            "next_action",
            "evidence",
        )
        table = document.add_table(rows=0, cols=2)
        table.style = "Table Grid"
        for field in fields:
            cells = table.add_row().cells
            cells[0].text = field
            cells[1].text = _display(record.get(field))
    paragraph = document.add_paragraph()
    paragraph.add_run("Giới hạn diễn giải: ").bold = True
    paragraph.add_run(
        "structural/automated/agent visual pass chỉ chứng minh gate tương ứng; không chứng minh legal correctness, không thay named human review và không tạo ground-truth accuracy."
    )


def _add_previews(
    document: DocumentType, catalog: CatalogData, preview_per_component: int
) -> None:
    document.add_heading("Preview annotation", level=1)
    document.add_paragraph(
        "Chỉ chọn train/val. Sealed test và test split không được nhúng. Preview dùng để kiểm tra hình thức annotation, không tự chứng minh label đúng."
    )
    selected = select_component_previews(catalog, per_component=preview_per_component)
    records = _records_by_id(catalog)
    selected_by_group: dict[str, list[PreviewAsset]] = defaultdict(list)
    for preview in selected:
        record = records[preview.dataset_id]
        selected_by_group[component_group(str(record.get("task") or ""), preview.dataset_id)].append(preview)
    for group in COMPONENT_ORDER:
        document.add_heading(group, level=2)
        previews = selected_by_group[group]
        if not previews:
            document.add_paragraph("Không có preview train/val phù hợp trong workbook.")
            continue
        for preview in previews:
            document.add_paragraph(
                f"dataset_id={preview.dataset_id} | sample_id={preview.sample_id} | split={preview.split} | "
                f"overlay={preview.overlay_kind} | metadata={preview.metadata}"
            )
            if preview.image_bytes:
                document.add_picture(BytesIO(preview.image_bytes), width=Inches(6.4))
            else:
                document.add_paragraph(
                    "[Placeholder] Workbook có metadata nhưng không có embedded image payload cho sample này."
                )


def _add_quality_and_risks(document: DocumentType, catalog: CatalogData) -> None:
    document.add_heading("Quality, risks và next actions", level=1)
    risk_rows = catalog.rows["06_Quality & Risks"]
    for row in risk_rows:
        document.add_heading(str(row["dataset_id"]), level=2)
        for label, field in (
            ("Leakage/duplicates", "leakage_or_duplicates"),
            ("Missing labels/ground truth", "missing_labels_or_ground_truth"),
            ("Domain shift", "domain_shift"),
            ("License/sharing", "license_or_sharing"),
            ("Human review", "human_review_status"),
            ("Validation", "validation_result"),
            ("Risk/gap", "risk_or_gap"),
            ("Blocker", "blocker"),
            ("Next action", "next_action"),
            ("Evidence", "evidence"),
        ):
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.add_run(f"{label}: ").bold = True
            paragraph.add_run(_display(row.get(field)))


def _set_table_font(table: Any, size: float = 7.5) -> None:
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(size)


def _add_rows_table(
    document: DocumentType,
    title: str,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> None:
    document.add_heading(title, level=2)
    if not rows:
        document.add_paragraph("Không có row trong workbook.")
        return
    table = document.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    for cell, column in zip(table.rows[0].cells, columns):
        cell.text = column
    for row in rows:
        cells = table.add_row().cells
        for cell, column in zip(cells, columns):
            cell.text = _display(row.get(column))
    _set_table_font(table)


def _add_appendix(document: DocumentType, catalog: CatalogData) -> None:
    section = document.add_section(WD_SECTION.NEW_PAGE)
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = Cm(1.4)
    section.bottom_margin = Cm(1.4)
    section.left_margin = Cm(1.4)
    section.right_margin = Cm(1.4)
    document.add_heading("Phụ lục kỹ thuật đầy đủ", level=1)
    document.add_paragraph(
        "Các bảng sau giữ nguyên giá trị từ workbook canonical. 'Chưa có evidence trong catalog' biểu thị ô trống, không phải kết luận phủ định."
    )
    overview_rows = [
        {
            "key": row[0] if len(row) > 0 else None,
            "value": row[1] if len(row) > 1 else None,
        }
        for row in catalog.overview_rows
    ]
    _add_rows_table(document, "Overview source rows", overview_rows, ("key", "value"))
    document.add_heading("Dataset Catalog — toàn bộ field", level=2)
    for record in catalog.catalog_rows:
        document.add_heading(str(record["dataset_id"]), level=3)
        table = document.add_table(rows=0, cols=2)
        table.style = "Table Grid"
        for field in REQUIRED_COLUMNS["01_Dataset Catalog"]:
            cells = table.add_row().cells
            cells[0].text = field
            value = record.get(field)
            if field == "source_url" and isinstance(value, str) and value.startswith(("http://", "https://")):
                cells[1].text = ""
                _add_hyperlink(cells[1].paragraphs[0], value, value)
            else:
                cells[1].text = _display(value)
        _set_table_font(table, 8)

    for sheet_name, title in (
        ("02_Split Summary", "Split Summary"),
        ("03_Label Schema", "Label Schema"),
        ("05_Usage Plan", "Usage Plan"),
        ("06_Quality & Risks", "Quality & Risks"),
        ("07_Provenance", "Provenance"),
        ("08_Data Dictionary", "Data Dictionary"),
    ):
        _add_rows_table(document, title, catalog.rows[sheet_name], REQUIRED_COLUMNS[sheet_name])

    preview_rows = [
        {
            "dataset_id": preview.dataset_id,
            "sample_id": preview.sample_id,
            "split": preview.split,
            "overlay_kind": preview.overlay_kind,
            "metadata": preview.metadata,
            "embedded_image": preview.image_bytes is not None,
        }
        for preview in catalog.previews
    ]
    _add_rows_table(
        document,
        "Preview Gallery Index",
        preview_rows,
        ("dataset_id", "sample_id", "split", "overlay_kind", "metadata", "embedded_image"),
    )


def _add_qa(document: DocumentType, catalog: CatalogData) -> None:
    records = catalog.catalog_rows
    lane_records = [row for row in records if "vietnam-lane-legal" in str(row["dataset_id"]).lower()]
    qa = (
        (
            "Vì sao catalog có nhiều data product hơn số dataset gốc?",
            "Catalog tách version/derived product khi membership hoặc ý nghĩa sử dụng thay đổi. Format-only export không được tính thành dataset mới.",
        ),
        (
            "Status active, provisional và limited-use khác nhau thế nào?",
            "Ý nghĩa chính thức nằm trong Data Dictionary. Active được dùng theo protocol hiện tại; provisional chưa qua đủ gate; limited-use chỉ dùng trong phạm vi hẹp đã ghi.",
        ),
        (
            "Nhóm kiểm soát data leakage như thế nào?",
            "Đối chiếu split origin, excluded samples, duplicate/leakage evidence và giữ test/sealed data ngoài preview hoặc training.",
        ),
        (
            "Sealed test được xử lý ra sao?",
            "Báo cáo chỉ trình bày count/status. Generator loại toàn bộ test khỏi preview và không đưa ground truth sealed test vào DOCX.",
        ),
        (
            "human_verified có được suy ra từ validator hoặc agent review không?",
            "Không. Trường này chỉ true khi workbook có evidence người thật; automated pass và agent visual review không tự nâng thành human verification.",
        ),
        (
            "Vietnam Lane Legal hiện có thể train production model chưa?",
            "Cần đọc đúng status, blocker và next_action của từng version. Các record hiện tại không cho phép suy diễn rằng legal semantics đã được người thật xác nhận.",
        ),
        (
            "Tại sao chưa công bố accuracy cho Vietnam Lane Legal?",
            "Chưa có ground truth và validation set human-approved phù hợp theo evidence hiện tại; vì vậy accuracy sẽ là claim không có cơ sở.",
        ),
        (
            "Các preview có chứng minh annotation đúng không?",
            "Không. Preview giúp mentor nhìn raw/overlay/metadata và phát hiện lỗi hình thức; correctness phải dựa trên review protocol và evidence.",
        ),
        (
            "License có cho phép chia sẻ toàn bộ dataset không?",
            "Không mặc định. Mỗi record có license_sharing riêng; cần tuân thủ nguồn official và giữ Restricted nếu evidence không cho phép public sharing.",
        ),
        (
            "Split nào do nguồn cung cấp, split nào do nhóm tạo?",
            "Cột split_origin trong Split Summary là nguồn đối chiếu. Không được gộp hai loại split mà không ghi rõ protocol.",
        ),
        (
            "Các annotation format có đồng nhất không?",
            "Không. Label Schema ghi riêng bbox, polyline, track ID, depth map, collision label, numeric sign value và metadata theo từng data product.",
        ),
        (
            "Nhóm xử lý domain shift Việt Nam thế nào?",
            "Domain shift được giữ thành risk cụ thể. Hướng xử lý là review dữ liệu Việt Nam, tạo validation split thật và chỉ promote khi qua gate tương ứng.",
        ),
        (
            "Missing labels được xử lý thế nào?",
            "Mẫu thiếu label phải được đánh dấu/exclude theo manifest; không tự coi là negative/background nếu evidence không nói vậy.",
        ),
        (
            "Model và metric trong báo cáo có phải kết quả đã đạt không?",
            "Không. planned_models và planned_metrics là Usage Plan; báo cáo này không đưa model result vào dataset catalog.",
        ),
        (
            "Điều kiện nào để dataset được coi là sẵn sàng hơn?",
            "Đóng blocker và next_action có evidence: named human review khi cần, split hợp lệ, license rõ, validation pass và provenance có thể truy vết.",
        ),
    )
    document.add_heading("Câu hỏi phản biện và trả lời gợi ý", level=1)
    document.add_paragraph(
        f"Catalog có {len(records)} data product; trong đó {len(lane_records)} record thuộc nhánh Vietnam Lane Legal. "
        "Các câu trả lời dưới đây là khung bảo vệ claim, không thay evidence chi tiết trong phụ lục."
    )
    for index, (question, answer) in enumerate(qa, start=1):
        document.add_heading(f"Câu {index}. {question}", level=2)
        document.add_paragraph(answer)


def generate_mentor_report(
    *,
    catalog_xlsx: str | Path,
    output_docx: str | Path,
    catalog_url: str,
    lane_legal_url: str,
    preview_per_component: int = 2,
    presentation_minutes: int = 15,
) -> Path:
    if presentation_minutes <= 0:
        raise ValueError("presentation_minutes must be > 0")
    catalog = load_catalog(catalog_xlsx)
    output = Path(output_docx)
    output.parent.mkdir(parents=True, exist_ok=True)

    document = Document()
    _configure_document(document)
    document.core_properties.title = "FA26AI71 - Dataset Mentor Report"
    document.core_properties.subject = "Dataset Catalog, Readiness, Quality & Technical Defense"
    document.core_properties.author = "FA26AI71 project team"
    _add_title_page(
        document,
        catalog=catalog,
        catalog_url=catalog_url,
        lane_legal_url=lane_legal_url,
        presentation_minutes=presentation_minutes,
    )
    _add_contents(document)
    _add_presentation_script(document, catalog, presentation_minutes)
    _add_readiness(document, catalog)
    _add_component_analysis(document, catalog)
    _add_lane_deep_dive(document, catalog)
    _add_previews(document, catalog, preview_per_component)
    _add_quality_and_risks(document, catalog)
    _add_appendix(document, catalog)
    _add_qa(document, catalog)
    document.save(output)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a mentor-facing DOCX report from the canonical dataset catalog."
    )
    parser.add_argument("--catalog-xlsx", type=Path, required=True)
    parser.add_argument("--output-docx", type=Path, required=True)
    parser.add_argument("--catalog-url", required=True)
    parser.add_argument("--lane-legal-url", required=True)
    parser.add_argument("--preview-per-component", type=int, default=2)
    parser.add_argument("--presentation-minutes", type=int, default=15)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = generate_mentor_report(
        catalog_xlsx=args.catalog_xlsx,
        output_docx=args.output_docx,
        catalog_url=args.catalog_url,
        lane_legal_url=args.lane_legal_url,
        preview_per_component=args.preview_per_component,
        presentation_minutes=args.presentation_minutes,
    )
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
