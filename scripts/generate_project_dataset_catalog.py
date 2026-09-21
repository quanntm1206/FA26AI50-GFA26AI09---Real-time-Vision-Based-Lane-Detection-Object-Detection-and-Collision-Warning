"""Generate the project-wide teacher-facing dataset catalog workbook."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence
from zipfile import ZipFile

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as WorksheetImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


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
VALID_STATUSES = {
    "active",
    "limited-use",
    "evaluation-only",
    "provisional",
    "pending",
    "rejected",
    "superseded",
}
EXPECTED_DATASET_IDS = (
    "bdd100k-detection-project-v1",
    "culane-official-v1",
    "kitti-depth-selection-v1",
    "kitti-object-project-split-v1",
    "kitti-tracking-official-v1",
    "ccd-project-split-v1",
    "integration-replay-v1",
    "bdd100k-lane-marking-audit-v1",
    "mtsd-v2",
    "mtsd-p121-subset-v1",
    "vn-traffic-signs-jaydenguyenx-v1",
    "vn-traffic-signs-maitam-v1",
    "vn-traffic-signs-nguyenquyhcmus-v1",
    "vietnam-p121-synthetic-v1",
    "vietnam-p121-synthetic-v2",
    "vietnam-lane-legal-candidate-v2",
    "vietnam-lane-legal-machine-provisional-v1",
    "vietnam-lane-legal-training-eligible-v1",
    "vietnam-lane-legal-public-ensemble-audited-v1",
    "vietnam-lane-legal-audited-training-eligible-v1",
)


@dataclass
class DatasetCatalogRecord:
    dataset_id: str
    name: str
    version: str
    task: str
    data_product_type: str
    usage_status: str
    owner: str
    purpose: str
    planned_models: str
    planned_metrics: str
    training_role: str
    evaluation_role: str
    total_samples: int
    file_count: int
    size_bytes: int
    annotation_unit: str
    label_summary: str
    split_summary: str
    validation_status: str
    license_sharing: str
    source_url: str
    local_path: str
    human_verified: bool | None
    blocker: str
    next_action: str
    last_verified: str
    evidence: str


@dataclass
class PreviewCandidate:
    dataset_id: str
    sample_id: str
    split: str
    sealed: bool
    image_path: Path | None
    overlay_kind: str
    metadata: str
    boxes: tuple[tuple[float, float, float, float, str], ...] = ()
    polylines: tuple[tuple[tuple[float, float], ...], ...] = ()
    aux_path: Path | None = None
    zip_path: Path | None = None
    zip_member: str | None = None


@dataclass
class CatalogBundle:
    records: list[DatasetCatalogRecord]
    split_rows: list[dict[str, Any]]
    label_rows: list[dict[str, Any]]
    usage_rows: list[dict[str, Any]]
    risk_rows: list[dict[str, Any]]
    provenance_rows: list[dict[str, Any]]
    previews: list[PreviewCandidate] = field(default_factory=list)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig") as stream:
        return sum(1 for line in stream if line.strip())


def _tree_stats(path: Path) -> tuple[int, int]:
    files = [item for item in path.rglob("*") if item.is_file()]
    return len(files), sum(item.stat().st_size for item in files)


def _zip_file_count(path: Path) -> int:
    with ZipFile(path) as archive:
        return len(archive.namelist())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_stats(path: Path, rows: Sequence[Mapping[str, Any]], image_key: str = "image_path") -> tuple[int, int]:
    files = 1
    size = path.stat().st_size
    external_image_roots = {
        "machine_provisional_v1",
        "public_ensemble_v1",
        "public_ensemble_audited_v1",
    }
    root = path.parent.parent if path.parent.name in external_image_roots | {"synthetic_train", "synthetic_train_v2"} else path.parent
    for row in rows:
        relative = row.get(image_key)
        if not relative:
            continue
        candidate = root / str(relative)
        if not candidate.is_file() and path.parent.name in external_image_roots:
            candidate = path.parents[1] / "candidate_pool_v2_finalscreening" / str(relative)
        if candidate.is_file():
            files += 1
            size += candidate.stat().st_size
    return files, size


def validate_catalog(records: Sequence[DatasetCatalogRecord]) -> None:
    seen: set[str] = set()
    for record in records:
        if record.dataset_id in seen:
            raise ValueError(f"duplicate dataset_id: {record.dataset_id}")
        seen.add(record.dataset_id)
        if record.usage_status not in VALID_STATUSES:
            raise ValueError(f"invalid usage_status for {record.dataset_id}: {record.usage_status}")
        if record.usage_status in {"provisional", "pending", "rejected", "superseded"} and record.human_verified is True:
            raise ValueError(f"human_verified cannot be true for {record.dataset_id}")
        if record.total_samples < 0 or record.file_count < 0 or record.size_bytes < 0:
            raise ValueError(f"negative count for {record.dataset_id}")


def select_preview_candidates(candidates: Sequence[PreviewCandidate], limit: int = 12) -> list[PreviewCandidate]:
    allowed = [item for item in candidates if not item.sealed and item.split.lower() not in {"test", "sealed_test"}]
    by_split: dict[str, dict[str, list[PreviewCandidate]]] = defaultdict(lambda: defaultdict(list))
    for item in allowed:
        if item.boxes:
            stratum = item.boxes[0][4]
        elif item.polylines:
            stratum = "lane"
        elif "class=" in item.metadata:
            stratum = item.metadata.split("class=", 1)[1].split(";", 1)[0]
        else:
            stratum = item.overlay_kind
        by_split[item.split][stratum].append(item)
    selected: list[PreviewCandidate] = []
    split_order = [split for split in ("train", "val", "dev", "unspecified") if split in by_split]
    split_order.extend(sorted(set(by_split) - set(split_order)))
    stratum_order = {split: list(groups) for split, groups in by_split.items()}
    cursors = {split: 0 for split in by_split}
    while len(selected) < limit and any(any(group for group in groups.values()) for groups in by_split.values()):
        for split in split_order:
            groups = by_split[split]
            order = stratum_order[split]
            for _ in order:
                stratum = order[cursors[split] % len(order)]
                cursors[split] += 1
                if groups[stratum]:
                    selected.append(groups[stratum].pop(0))
                    break
            if len(selected) >= limit:
                break
    return selected


def _decode_candidate(candidate: PreviewCandidate) -> np.ndarray | None:
    if candidate.zip_path and candidate.zip_member:
        with ZipFile(candidate.zip_path) as archive:
            data = np.frombuffer(archive.read(candidate.zip_member), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if candidate.image_path and candidate.image_path.is_file():
        if candidate.image_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            capture = cv2.VideoCapture(str(candidate.image_path))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
            ok, frame = capture.read()
            capture.release()
            return frame if ok else None
        encoded = np.fromfile(candidate.image_path, dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return None


def _fit_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return panel


def _overlay(candidate: PreviewCandidate, raw: np.ndarray) -> np.ndarray:
    labeled = raw.copy()
    for index, (x1, y1, x2, y2, label) in enumerate(candidate.boxes):
        color = ((37 + 53 * index) % 255, (190 + 31 * index) % 255, (80 + 71 * index) % 255)
        p1 = (round(x1), round(y1))
        p2 = (round(x2), round(y2))
        cv2.rectangle(labeled, p1, p2, color, 3)
        cv2.putText(labeled, label[:28], (p1[0], max(18, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    for index, polyline in enumerate(candidate.polylines):
        points = np.asarray([[round(x), round(y)] for x, y in polyline], dtype=np.int32)
        if len(points) >= 2:
            color = ((40 + index * 70) % 255, 230, (80 + index * 40) % 255)
            cv2.polylines(labeled, [points], False, color, 4, cv2.LINE_AA)
    if candidate.overlay_kind in {"mask", "depth"} and candidate.aux_path and candidate.aux_path.is_file():
        encoded = np.fromfile(candidate.aux_path, dtype=np.uint8)
        mode = cv2.IMREAD_UNCHANGED if candidate.overlay_kind == "depth" else cv2.IMREAD_GRAYSCALE
        aux = cv2.imdecode(encoded, mode)
        if aux is not None:
            aux = cv2.resize(aux, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)
            if candidate.overlay_kind == "depth":
                valid = aux > 0
                normalized = np.zeros(aux.shape, dtype=np.uint8)
                if np.any(valid):
                    values = aux[valid].astype(np.float32)
                    lo, hi = np.percentile(values, [2, 98])
                    normalized = np.clip((aux.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
                colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
                labeled = cv2.addWeighted(raw, 0.45, colorized, 0.55, 0)
            else:
                mask = aux > 0
                color = np.zeros_like(raw)
                color[:, :, 1] = 255
                labeled[mask] = cv2.addWeighted(raw, 0.35, color, 0.65, 0)[mask]
    return labeled


def render_preview_card(candidate: PreviewCandidate, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    decoded = _decode_candidate(candidate)
    panel_width, panel_height = 480, 270
    if decoded is None:
        raw = np.full((panel_height, panel_width, 3), 238, dtype=np.uint8)
        cv2.putText(raw, "PREVIEW UNAVAILABLE", (70, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 40, 180), 2, cv2.LINE_AA)
        cv2.putText(raw, "No local image payload", (105, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
        labeled = raw.copy()
    else:
        raw = _fit_panel(decoded, panel_width, panel_height)
        labeled = _fit_panel(_overlay(candidate, decoded), panel_width, panel_height)
    header, footer = 55, 38
    canvas = np.full((header + panel_height + footer, panel_width * 2, 3), 255, dtype=np.uint8)
    canvas[header : header + panel_height, :panel_width] = raw
    canvas[header : header + panel_height, panel_width:] = labeled
    cv2.putText(canvas, "RAW", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, "LABEL / METADATA", (panel_width + 18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    footer_text = f"{candidate.dataset_id} | {candidate.sample_id} | split={candidate.split} | {candidate.metadata}"
    cv2.putText(canvas, footer_text[:150], (12, header + panel_height + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not ok:
        raise ValueError(f"unable to encode preview: {output}")
    encoded.tofile(output)
    return output


def _style_table(sheet: Any, freeze: str = "A2") -> None:
    sheet.freeze_panes = freeze
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="0F766E")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.row_dimensions[1].height = 34
    for column in range(1, sheet.max_column + 1):
        sample = [str(sheet.cell(row=row, column=column).value or "") for row in range(1, min(sheet.max_row, 80) + 1)]
        sheet.column_dimensions[get_column_letter(column)].width = min(max(max(map(len, sample), default=8) + 2, 11), 44)
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def _append_dict_rows(sheet: Any, rows: Sequence[Mapping[str, Any]], headers: Sequence[str] | None = None) -> None:
    if not headers:
        headers = list(dict.fromkeys(key for row in rows for key in row))
    sheet.append(list(headers))
    for row in rows:
        sheet.append([row.get(header) for header in headers])


def create_catalog_workbook(
    bundle: CatalogBundle,
    *,
    preview_paths: Mapping[tuple[str, str], Path],
    output_path: str | Path,
    lane_detail_sheet_url: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)
    sheets = {name: workbook.create_sheet(name) for name in REQUIRED_SHEETS}

    overview = sheets["00_Overview"]
    overview.append(["FA26AI71 - Dataset Catalog & Readiness", "Mentor view"])
    overview.append(["Mục tiêu", "Dataset nào đang dùng, chứa gì, dùng ở đâu và còn rủi ro nào."])
    overview.append(["Tổng data product", len(bundle.records)])
    overview.append(["Tổng dung lượng tham chiếu", sum(record.size_bytes for record in bundle.records)])
    for status, count in sorted(Counter(record.usage_status for record in bundle.records).items()):
        overview.append([f"usage_status: {status}", count])
    for task, count in sorted(Counter(record.task for record in bundle.records).items()):
        overview.append([f"task: {task}", count])
    for owner, count in sorted(Counter(record.owner for record in bundle.records).items()):
        overview.append([f"Phụ trách: {owner}", count])
    overview.append(["Cảnh báo license", "Kiểm tra từng dòng license_sharing; CULane giới hạn chia sẻ, MTSD là CC BY-NC-SA, một nguồn Vietnam có license chưa xác định."])
    overview.append(["Cảnh báo provisional", f"{sum(record.usage_status == 'provisional' for record in bundle.records)} data product chỉ được dùng theo giới hạn đã ghi; không coi là human-approved."])
    overview.append(["Cảnh báo sealed test", "Chỉ hiện count/status; không nhúng ảnh hoặc ground truth từ split sealed/test."])
    overview.append(["Cảnh báo ground truth", "Một số official test không có public labels; KITTI Depth không có training pairs; Lane Legal chưa qua human gate."])
    overview.append(["Lane Legal detail", lane_detail_sheet_url])
    lane_link = overview.cell(overview.max_row, 2)
    lane_link.hyperlink = lane_detail_sheet_url
    lane_link.style = "Hyperlink"
    overview.append(["Cảnh báo", "Không preview sealed test; provisional/rejected không được trình bày như approved data."])
    overview["A1"].font = Font(size=18, bold=True, color="FFFFFF")
    overview["B1"].font = Font(size=14, bold=True, color="FFFFFF")
    for cell in overview[1]:
        cell.fill = PatternFill("solid", fgColor="B91C1C")
    overview.column_dimensions["A"].width = 34
    overview.column_dimensions["B"].width = 95
    catalog = sheets["01_Dataset Catalog"]
    catalog_rows = [asdict(record) for record in bundle.records]
    _append_dict_rows(catalog, catalog_rows)
    status_column = list(catalog_rows[0]).index("usage_status") + 1 if catalog_rows else 1
    fills = {
        "active": "DCFCE7",
        "limited-use": "FEF3C7",
        "evaluation-only": "DBEAFE",
        "provisional": "FFEDD5",
        "pending": "F3F4F6",
        "rejected": "FEE2E2",
        "superseded": "E5E7EB",
    }
    for row_index in range(2, catalog.max_row + 1):
        status = catalog.cell(row_index, status_column).value
        catalog.cell(row_index, status_column).fill = PatternFill("solid", fgColor=fills.get(status, "FFFFFF"))
    if catalog_rows:
        source_column = list(catalog_rows[0]).index("source_url") + 1
        for row_index in range(2, catalog.max_row + 1):
            cell = catalog.cell(row_index, source_column)
            if isinstance(cell.value, str) and cell.value.startswith(("http://", "https://")):
                cell.hyperlink = cell.value
                cell.style = "Hyperlink"

    _append_dict_rows(sheets["02_Split Summary"], bundle.split_rows)
    _append_dict_rows(sheets["03_Label Schema"], bundle.label_rows)

    gallery = sheets["04_Preview Gallery"]
    gallery.append(["dataset_id", "sample_id", "preview", "split", "overlay_kind", "metadata"])
    for row_index, candidate in enumerate(bundle.previews, 2):
        gallery.append([candidate.dataset_id, candidate.sample_id, "", candidate.split, candidate.overlay_kind, candidate.metadata])
        preview = preview_paths.get((candidate.dataset_id, candidate.sample_id))
        if preview and preview.is_file():
            image = WorksheetImage(str(preview))
            image.width = 480
            image.height = 182
            gallery.add_image(image, f"C{row_index}")
            gallery.row_dimensions[row_index].height = 138
    gallery.column_dimensions["C"].width = 69

    _append_dict_rows(sheets["05_Usage Plan"], bundle.usage_rows)
    _append_dict_rows(sheets["06_Quality & Risks"], bundle.risk_rows)
    _append_dict_rows(sheets["07_Provenance"], bundle.provenance_rows)
    dictionary_rows = [
        {"field": "active", "meaning": "Đang dùng cho training/evaluation theo protocol hiện tại."},
        {"field": "limited-use", "meaning": "Chỉ dùng cho mục đích hẹp đã ghi, không mở rộng kết luận."},
        {"field": "evaluation-only", "meaning": "Chỉ benchmark/evaluate; không có hoặc không cho phép training pairs."},
        {"field": "provisional", "meaning": "Dữ liệu tạm thời/machine/synthetic; phải giữ giới hạn sử dụng."},
        {"field": "pending", "meaning": "Chờ audit, human review, license hoặc promotion vào canonical."},
        {"field": "rejected", "meaning": "Đã audit và loại khỏi mục tiêu đã nêu; giữ để minh bạch."},
        {"field": "superseded", "meaning": "Phiên bản cũ đã được thay thế nhưng giữ provenance."},
        {"field": "human_verified", "meaning": "Chỉ true khi có bằng chứng review người thật; không suy diễn từ model output."},
        {"field": "sealed_test", "meaning": "Chỉ hiện count/status; không hiện ảnh hoặc ground truth."},
        {"field": "file_count/size_bytes", "meaning": "Lấy từ inventory hoặc payload/report thực tế, không ước lượng web."},
    ]
    _append_dict_rows(sheets["08_Data Dictionary"], dictionary_rows)

    for name, sheet in sheets.items():
        if name != "00_Overview":
            _style_table(sheet)
    workbook.save(output)
    return output


def _inventory(data_root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with (data_root / "dataset_inventory.csv").open(encoding="utf-8-sig") as stream:
        import csv

        for row in csv.DictReader(stream):
            rows[row["dataset"]] = {
                "files": int(row["files"]),
                "bytes": int(row["bytes"]),
                "hash": row["structural_sha256"],
                "status": row["status"],
            }
    return rows


def _package_catalogs(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in root.glob("*/dataset_catalog.json"):
        result[path.parent.name] = _read_json(path)
    return result


def _record(**kwargs: Any) -> DatasetCatalogRecord:
    return DatasetCatalogRecord(last_verified=date.today().isoformat(), **kwargs)


def _split(
    dataset_id: str,
    split: str,
    samples: int,
    *,
    labeled_samples: int | None = None,
    instances: int | None = None,
    excluded_samples: int = 0,
    sealed: bool = False,
    split_origin: str = "source-defined",
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "split": split,
        "samples": samples,
        "labeled_samples": labeled_samples,
        "instances": instances,
        "excluded_samples": excluded_samples,
        "sealed": sealed,
        "split_origin": split_origin,
    }


def _label(
    dataset_id: str,
    label: str,
    instances: int | None,
    annotation_format: str,
    meaning: str,
    *,
    label_id: int | str | None = None,
    label_type: str = "class_or_attribute",
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "label": label,
        "label_id": label_id,
        "label_type": label_type,
        "instances": instances,
        "annotation_format": annotation_format,
        "meaning": meaning,
    }


def _risk(record: DatasetCatalogRecord, risk: str, evidence: str) -> dict[str, Any]:
    combined = f"{risk} {record.blocker}".lower()
    no_separate_finding = "Không có kết luận riêng trong evidence hiện tại"
    return {
        "dataset_id": record.dataset_id,
        "usage_status": record.usage_status,
        "leakage_or_duplicates": risk if any(term in combined for term in ("duplicate", "overlap", "leakage", "group-disjoint")) else no_separate_finding,
        "missing_labels_or_ground_truth": risk if any(term in combined for term in ("unlabeled", "no public", "ground truth", "no training", "no approved", "no human")) else no_separate_finding,
        "domain_shift": record.blocker if "domain" in combined else no_separate_finding,
        "license_or_sharing": record.license_sharing,
        "human_review_status": "verified" if record.human_verified is True else "not verified" if record.human_verified is False else "not asserted by current evidence",
        "validation_result": record.validation_status,
        "risk_or_gap": risk,
        "blocker": record.blocker,
        "next_action": record.next_action,
        "evidence": evidence,
    }


def _provenance(record: DatasetCatalogRecord, structural_sha256: str | None = None) -> dict[str, Any]:
    return {
        "dataset_id": record.dataset_id,
        "official_source": record.source_url,
        "canonical_or_staging_path": record.local_path,
        "artifact_sha256": structural_sha256 or "not recorded in current evidence",
        "manifest_or_report": record.evidence,
        "citation_or_source": record.source_url,
        "license_or_sharing_evidence": record.license_sharing,
        "last_verified": record.last_verified,
    }


def _usage(record: DatasetCatalogRecord) -> dict[str, Any]:
    return {
        "dataset_id": record.dataset_id,
        "owner": record.owner,
        "component": record.task,
        "purpose": record.purpose,
        "planned_models": record.planned_models,
        "planned_metrics": record.planned_metrics,
        "training_role": record.training_role,
        "evaluation_role": record.evaluation_role,
    }


def _jsonl_candidates(
    dataset_id: str,
    manifest: Path,
    image_root: Path,
    *,
    overlay_kind: str,
    aux_key: str | None = None,
    box_key: str | None = None,
    metadata_key: str | None = None,
    max_rows: int = 30,
) -> list[PreviewCandidate]:
    candidates: list[PreviewCandidate] = []
    for row in _read_jsonl(manifest)[:max_rows]:
        split = str(row.get("split", "unspecified"))
        image_value = row.get("image_path", row.get("image", row.get("video")))
        if not image_value:
            continue
        image_path = image_root / str(image_value)
        aux_path = image_root / str(row[aux_key]) if aux_key and row.get(aux_key) else None
        boxes: list[tuple[float, float, float, float, str]] = []
        if box_key:
            for instance in row.get(box_key, []):
                bbox = instance.get("bbox_xyxy")
                if bbox:
                    boxes.append((*map(float, bbox), str(instance.get("sign_type", "object"))))
        candidates.append(
            PreviewCandidate(
                dataset_id,
                str(row.get("image_id", row.get("sample_id", row.get("video_id", len(candidates))))),
                split,
                split == "test",
                image_path,
                overlay_kind,
                str(row.get(metadata_key, "")) if metadata_key else "",
                boxes=tuple(boxes),
                aux_path=aux_path,
            )
        )
    return candidates


def _load_bdd_detection_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    root = data_root / "canonical/BDD100K"
    names = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
    candidates: list[PreviewCandidate] = []
    for split in ("train", "val"):
        rows = _read_jsonl(root / f"manifests/{split}.jsonl")[:limit]
        for row in rows:
            image_path = root / row["image"]
            image = _decode_candidate(PreviewCandidate("", "", split, False, image_path, "", ""))
            if image is None:
                continue
            boxes = []
            label_path = root / row["label"]
            if label_path.is_file():
                for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                    values = line.split()
                    if len(values) != 5:
                        continue
                    class_id, xc, yc, width, height = map(float, values)
                    x1 = (xc - width / 2) * image.shape[1]
                    y1 = (yc - height / 2) * image.shape[0]
                    x2 = (xc + width / 2) * image.shape[1]
                    y2 = (yc + height / 2) * image.shape[0]
                    boxes.append((x1, y1, x2, y2, names[int(class_id)]))
            candidates.append(PreviewCandidate("bdd100k-detection-project-v1", image_path.stem, split, False, image_path, "bbox", f"boxes={len(boxes)}", boxes=tuple(boxes)))
    return select_preview_candidates(candidates, limit)


def _load_culane_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    root = data_root / "canonical/CULane"
    candidates = []
    for split, list_name in (("train", "train_gt.txt"), ("val", "val.txt")):
        lines = (root / "list" / list_name).read_text(encoding="utf-8-sig").splitlines()[:limit]
        for line in lines:
            parts = line.split()
            relative = parts[0].lstrip("/")
            image_path = root / relative
            if len(parts) > 1 and parts[1].endswith(".png"):
                mask = root / parts[1].lstrip("/")
            else:
                mask = root / "laneseg_label_w16" / Path(relative).with_suffix(".png")
            candidates.append(PreviewCandidate("culane-official-v1", image_path.stem + f"-{len(candidates)}", split, False, image_path, "mask", "lane segmentation", aux_path=mask))
    return select_preview_candidates(candidates, limit)


def _resolve_kitti_path(data_root: Path, value: str) -> Path:
    normalized = value.replace("\\", "/")
    replacements = {
        "KITTI/object/": "canonical/KITTI/Object/",
        "KITTI/depth_selection/": "canonical/KITTI/Depth/depth_selection/",
        "canonical/KITTI/": "canonical/KITTI/",
    }
    for prefix, replacement in replacements.items():
        if normalized.startswith(prefix):
            normalized = replacement + normalized[len(prefix) :]
            break
    return data_root / normalized


def _load_kitti_depth_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    manifest = data_root / "canonical/KITTI/Depth/manifests/depth_val.jsonl"
    candidates = []
    for row in _read_jsonl(manifest)[:limit]:
        candidates.append(PreviewCandidate("kitti-depth-selection-v1", row["sample_id"], "val", False, _resolve_kitti_path(data_root, row["image"]), "depth", "metric depth ground truth", aux_path=_resolve_kitti_path(data_root, row["ground_truth"])))
    return candidates


def _kitti_boxes(label_path: Path, frame_index: int | None = None) -> tuple[tuple[float, float, float, float, str], ...]:
    boxes = []
    if not label_path.is_file():
        return ()
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        values = line.split()
        if frame_index is None and len(values) >= 8:
            label = values[0]
            coords = values[4:8]
        elif frame_index is not None and len(values) >= 10 and int(values[0]) == frame_index:
            label = f"{values[2]}#{values[1]}"
            coords = values[6:10]
        else:
            continue
        if label.startswith("DontCare"):
            continue
        boxes.append((*map(float, coords), label))
    return tuple(boxes)


def _load_kitti_object_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    candidates = []
    for split in ("train", "val"):
        rows = _read_jsonl(data_root / f"canonical/KITTI/Object/manifests/object_{split}.jsonl")[:limit]
        for row in rows:
            image = _resolve_kitti_path(data_root, row["image"])
            label = _resolve_kitti_path(data_root, row["label"])
            boxes = _kitti_boxes(label)
            candidates.append(PreviewCandidate("kitti-object-project-split-v1", row["sample_id"], split, False, image, "bbox", f"objects={len(boxes)}", boxes=boxes))
    return select_preview_candidates(candidates, limit)


def _load_tracking_previews(data_root: Path, dataset_id: str, limit: int) -> list[PreviewCandidate]:
    candidates = []
    for split in ("dev", "val"):
        rows = _read_jsonl(data_root / f"canonical/Integration/{split}/manifest.jsonl")[:limit]
        for row in rows:
            image = data_root / row["image"]
            label = data_root / row["label"]
            boxes = _kitti_boxes(label, int(row["frame_index"]))
            candidates.append(PreviewCandidate(dataset_id, f"{row['sequence_id']}-{row['frame_id']}", split, False, image, "bbox", f"tracks={len(boxes)}", boxes=boxes))
    return select_preview_candidates(candidates, limit)


def _load_ccd_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    root = data_root / "canonical/CCD"
    candidates = []
    for split in ("train", "val"):
        rows = _read_jsonl(root / f"manifests/{split}.jsonl")
        selected = []
        for class_name in ("normal", "crash"):
            selected.extend([row for row in rows if row["class_name"] == class_name][: max(1, limit // 4)])
        for row in selected:
            video = root / str(row["video"]).replace("CarCrash/videos/", "videos/")
            candidates.append(PreviewCandidate("ccd-project-split-v1", row["video_id"] + f"-{split}", split, False, video, "metadata", f"class={row['class_name']}"))
    return select_preview_candidates(candidates, limit)


def _load_bdd_lane_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    archive_path = data_root / "staging/BDD100K_Lane/bdd100k_labels.zip"
    image_root = data_root / "canonical/BDD100K/images/100k"
    candidates = []
    with ZipFile(archive_path) as archive:
        for split in ("train", "val"):
            members = [name for name in archive.namelist() if name.startswith(f"100k/{split}/") and name.endswith(".json")][:limit]
            for member in members:
                row = json.loads(archive.read(member))
                polylines = []
                categories = []
                for obj in row.get("frames", [{}])[0].get("objects", []):
                    if not str(obj.get("category", "")).startswith("lane/") or not obj.get("poly2d"):
                        continue
                    polylines.append(tuple((float(point[0]), float(point[1])) for point in obj["poly2d"]))
                    categories.append(obj["category"].replace("lane/", ""))
                image = image_root / split / f"{row['name']}.jpg"
                candidates.append(PreviewCandidate("bdd100k-lane-marking-audit-v1", row["name"], split, False, image, "polyline", f"lanes={len(polylines)}; {','.join(sorted(set(categories)))[:60]}", polylines=tuple(polylines)))
    return select_preview_candidates(candidates, limit)


def _load_mtsd_subset_previews(data_root: Path, limit: int) -> list[PreviewCandidate]:
    root = data_root / "staging/MTSD/p121_candidates"
    candidates = []
    for row in _read_json(root / "manifest.json"):
        boxes = tuple((float(box["xmin"]), float(box["ymin"]), float(box["xmax"]), float(box["ymax"]), "P.121") for box in row["bboxes_xyxy"])
        candidates.append(PreviewCandidate("mtsd-p121-subset-v1", row["image_id"], row["split"], False, root / "images" / f"{row['image_id']}.jpg", "bbox", f"instances={row['instance_count']}; numeric=unverified", boxes=boxes))
    return select_preview_candidates(candidates, limit)


def _zip_yolo_previews(
    dataset_id: str,
    zip_path: Path,
    image_prefixes: Sequence[str],
    classes_member: str,
    limit: int,
) -> list[PreviewCandidate]:
    candidates = []
    with ZipFile(zip_path) as archive:
        names = archive.namelist()
        classes = archive.read(classes_member).decode("utf-8-sig", "replace").replace("\r", "").splitlines()
        for prefix in image_prefixes:
            split = "train" if "/train/" in prefix else "val" if "/val/" in prefix else "unspecified"
            members = [name for name in names if name.startswith(prefix) and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}][:limit]
            for member in members:
                data = np.frombuffer(archive.read(member), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    continue
                label_member = member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                boxes = []
                if label_member in names:
                    for line in archive.read(label_member).decode("utf-8-sig", "replace").splitlines():
                        values = line.split()
                        if len(values) < 5:
                            continue
                        class_id, xc, yc, width, height = map(float, values[:5])
                        label = classes[int(class_id)] if int(class_id) < len(classes) else str(int(class_id))
                        boxes.append(((xc - width / 2) * image.shape[1], (yc - height / 2) * image.shape[0], (xc + width / 2) * image.shape[1], (yc + height / 2) * image.shape[0], label))
                candidates.append(PreviewCandidate(dataset_id, Path(member).stem + f"-{split}", split, False, None, "bbox", f"labels={len(boxes)}", boxes=tuple(boxes), zip_path=zip_path, zip_member=member))
    return select_preview_candidates(candidates, limit)


def _zip_classification_previews(dataset_id: str, zip_path: Path, prefix: str, limit: int) -> list[PreviewCandidate]:
    candidates = []
    with ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.startswith(prefix) and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}][:limit]
        for member in members:
            label = Path(member).parent.name
            candidates.append(PreviewCandidate(dataset_id, Path(member).stem, "unspecified", False, None, "metadata", f"class={label}", zip_path=zip_path, zip_member=member))
    return candidates


def _load_p121_previews(data_root: Path, version: str, dataset_id: str, limit: int) -> list[PreviewCandidate]:
    root = data_root / f"staging/Vietnam_P121_CUSTOM/{version}"
    candidates = []
    for row in _read_jsonl(root / "train.jsonl")[:limit]:
        boxes = tuple((*map(float, instance["bbox_xyxy"]), f"P.121={instance['distance_value_m']}m") for instance in row["instances"])
        candidates.append(PreviewCandidate(dataset_id, row["image_id"], "train", False, data_root / "staging/Vietnam_P121_CUSTOM" / row["image_path"], "bbox", "synthetic=true", boxes=boxes))
    return candidates


def _load_lane_candidates(data_root: Path, manifest: Path, dataset_id: str, limit: int, labeled: bool) -> list[PreviewCandidate]:
    image_root = data_root / "staging/Vietnam_Lane_Legal_CUSTOM/candidate_pool_v2_finalscreening"
    rows = _read_jsonl(manifest)
    if labeled:
        ordered = sorted(rows, key=lambda row: ({"high": 0, "medium": 1, "low": 2, "unresolved": 3}.get(row.get("machine_annotation", {}).get("quality_tier", "unresolved"), 9), row["image_id"]))
    else:
        ordered = rows
    candidates = []
    for row in ordered:
        split = row.get("split", row.get("proposed_split", "unspecified"))
        polylines = tuple(tuple((float(x), float(y)) for x, y in marking.get("polyline_px", [])) for marking in row.get("markings", []))
        tier = row.get("machine_annotation", {}).get("quality_tier", "unlabeled")
        candidates.append(PreviewCandidate(dataset_id, row["image_id"], split, split == "test", image_root / row["image_path"], "polyline" if polylines else "metadata", f"tier={tier}; human_verified=false", polylines=polylines))
    return select_preview_candidates(candidates, limit)


def build_catalog(
    *,
    data_root: str | Path,
    artifact_root: str | Path,
    upload_packages_root: str | Path,
    preview_per_version: int = 12,
) -> CatalogBundle:
    data = Path(data_root)
    artifacts = Path(artifact_root)
    packages = Path(upload_packages_root)
    inventory = _inventory(data)
    package_catalogs = _package_catalogs(packages)
    bdd_catalog = package_catalogs["01_TRIET_KAGGLE"]["datasets"]["BDD100K"]
    culane_catalog = package_catalogs["02_QUAN_CULANE"]["datasets"]["CULane"]
    khang = package_catalogs["03_KHANG_DEPTH_TTC"]["datasets"]
    integration_catalog = package_catalogs["00_SHARED_INTEGRATION"]["datasets"]["Integration"]
    bdd_lane = _read_json(data / "staging/audit_output/bdd_lane_audit.json")
    mtsd = _read_json(data / "staging/audit_output/mtsd_audit.json")
    mtsd_extended = _read_json(data / "staging/audit_output/mtsd_p121_extended_audit.json")
    traffic_audit = _read_json(data / "staging/audit_output/vietnamese_traffic_signs_audit.json")
    traffic_sources = _read_json(data / "staging/audit_output/vietnamese_traffic_sign_candidate_screen.json")["sources"]
    p121_v1 = _read_json(data / "staging/Vietnam_P121_CUSTOM/synthetic_train/generation_report.json")
    p121_v2 = _read_json(data / "staging/Vietnam_P121_CUSTOM/synthetic_train_v2/generation_report.json")
    lane_selection = _read_json(data / "staging/Vietnam_Lane_Legal_CUSTOM/candidate_pool_v2_finalscreening/selection_report.json")
    lane_fusion = _read_json(artifacts / "lane_legal/machine_fusion_report.json")
    lane_receipt = _read_json(artifacts / "lane_legal/machine_provisional_release_receipt.json")
    lane_accuracy_audit = _read_json(artifacts / "lane_legal/accuracy_audit/final_audit_report.json")

    records: list[DatasetCatalogRecord] = []
    split_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    risks: dict[str, tuple[str, str]] = {}

    def add(record: DatasetCatalogRecord, split_data: Iterable[dict[str, Any]], labels: Iterable[dict[str, Any]], risk: str, risk_evidence: str) -> None:
        records.append(record)
        split_rows.extend(split_data)
        label_rows.extend(labels)
        risks[record.dataset_id] = (risk, risk_evidence)

    inv = inventory["BDD100K"]
    record = _record(dataset_id="bdd100k-detection-project-v1", name="BDD100K Detection", version="project-v1", task="object detection", data_product_type="official + project view", usage_status="active", owner="Triết", purpose="Train/evaluate detector and provide traffic objects", planned_models="YOLOv10n/s/m + ByteTrack", planned_metrics="mAP50-95, mAP50, per-class precision/recall; HOTA/IDF1/MOTA", training_role="69,863 labeled train images", evaluation_role="10,000 labeled val; official test inference only", total_samples=100000, file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="2D bbox", label_summary="10 road-object classes", split_summary="train=70,000 (69,863 labeled); val=10,000; test=20,000 unlabeled", validation_status="PASS", license_sharing="BDD100K terms; private project access", source_url="https://bdd-data.berkeley.edu/", local_path="canonical/BDD100K", human_verified=None, blocker="137 train images have no annotation record", next_action="Train only from labeled manifest; never treat excluded images as background", evidence="canonical/BDD100K/DATASET_README.md; dataset_inventory.csv")
    add(record, [_split(record.dataset_id, "train", 70000, labeled_samples=bdd_catalog["train_labeled"], excluded_samples=137, sealed=False), _split(record.dataset_id, "val", bdd_catalog["val_labeled"], labeled_samples=10000, excluded_samples=0, sealed=False), _split(record.dataset_id, "test", 20000, labeled_samples=0, excluded_samples=0, sealed=True)], [_label(record.dataset_id, name, None, "YOLO bbox", "BDD100K detection class", label_id=class_id, label_type="bbox_class") for class_id, name in enumerate(("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"))], "Official test has no public detection labels; 137 train images are unlabeled.", "BDD100K DATASET_README")

    inv = inventory["CULane"]
    record = _record(dataset_id="culane-official-v1", name="CULane", version="official corrected annotations", task="lane detection", data_product_type="official", usage_status="active", owner="Quân", purpose="Lane model comparison and official scenario benchmark", planned_models="Canny-Hough, UFLD-R18, LaneATT, RESA, CLRNet", planned_metrics="Overall/per-scenario CULane F1, FPS, p95 latency, VRAM", training_role="Official train", evaluation_role="Official val; sealed official scenario test", total_samples=sum(culane_catalog.values()), file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="lane polyline / segmentation mask", label_summary="Lane presence and lane geometry", split_summary=f"train={culane_catalog['train']}; val={culane_catalog['val']}; test={culane_catalog['test']}", validation_status="PASS", license_sharing="Private internal access; redistribution prohibited", source_url="https://xingangpan.github.io/projects/CULane.html", local_path="canonical/CULane", human_verified=None, blocker="Strong domain difference from Vietnam road scenes", next_action="Use official protocol, then analyze Vietnam failure cases separately", evidence="canonical/CULane/DATASET_README.md; dataset_inventory.csv")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=key == "test") for key, value in culane_catalog.items()], [_label(record.dataset_id, "lane marking", None, "polyline + PNG mask", "Lane center/segmentation supervision")], "License forbids public redistribution; test contains nine official scenarios.", "CULane DATASET_README")

    inv = inventory["KITTI Depth"]
    record = _record(dataset_id="kitti-depth-selection-v1", name="KITTI Depth Selection", version="project-v1", task="metric depth", data_product_type="official evaluation view", usage_status="evaluation-only", owner="Khang", purpose="Evaluate pretrained metric-depth models", planned_models="Depth Anything V2 Metric Small, Metric3D, UniDepth", planned_metrics="MAE, AbsRel, SqRel, RMSE, RMSE-log, delta1/2/3, valid ratio", training_role="No training pairs", evaluation_role="1,000 labeled validation images", total_samples=1500, file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="16-bit depth map", label_summary="Metric depth ground truth", split_summary="train=0; labeled val=1,000; unlabeled test=500", validation_status="PASS / evaluation-only", license_sharing="KITTI research terms; private project access", source_url="https://www.cvlibs.net/datasets/kitti/eval_depth.php", local_path="canonical/KITTI/Depth", human_verified=None, blocker="No training pairs in downloaded package", next_action="Benchmark official pretrained checkpoints only", evidence="03_KHANG_DEPTH_TTC/dataset_catalog.json; dataset_inventory.csv")
    add(record, [_split(record.dataset_id, "train", 0, labeled_samples=0, sealed=False), _split(record.dataset_id, "val", khang["KITTI Depth"]["labeled_val"], labeled_samples=1000, sealed=False), _split(record.dataset_id, "test", 500, labeled_samples=0, sealed=True)], [_label(record.dataset_id, "metric depth", 1000, "16-bit PNG", "Per-pixel depth for official validation")], "Evaluation-only; reporting fine-tuning would be unsupported.", "KITTI Depth package catalog")

    inv = inventory["KITTI Object"]
    object_counts = khang["KITTI Object"]
    record = _record(dataset_id="kitti-object-project-split-v1", name="KITTI Object", version="project split v1", task="object distance / detection", data_product_type="official + project split", usage_status="active", owner="Khang", purpose="Object-region distance evaluation and calibration support", planned_models="Frozen detector + metric-depth models", planned_metrics="Object-distance MAE; supporting 2D/3D object diagnostics", training_role="Project train split from official training", evaluation_role="Project val; official unlabeled test excluded", total_samples=object_counts["project_train"] + object_counts["project_val"], file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="2D/3D bbox + calibration", label_summary="KITTI road-object classes", split_summary=f"project train={object_counts['project_train']}; project val={object_counts['project_val']}", validation_status="PASS", license_sharing="KITTI research terms; private project access", source_url="https://www.cvlibs.net/datasets/kitti/eval_object.php", local_path="canonical/KITTI/Object", human_verified=None, blocker="Official test has no public labels and is not included", next_action="Use project split only for object-distance evaluation", evidence="03_KHANG_DEPTH_TTC/dataset_catalog.json; object manifests")
    add(record, [_split(record.dataset_id, "train", object_counts["project_train"], labeled_samples=object_counts["project_train"], sealed=False), _split(record.dataset_id, "val", object_counts["project_val"], labeled_samples=object_counts["project_val"], sealed=False), _split(record.dataset_id, "test", 0, labeled_samples=0, sealed=True)], [_label(record.dataset_id, label, None, "KITTI label_2", "2D/3D object class") for label in ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc", "DontCare")], "Project split must remain group-disjoint and official test unlabeled.", "KITTI Object manifests")

    inv = inventory["KITTI Tracking"]
    tracking_train = sum(1 for _ in (data / "canonical/KITTI/Tracking/training/image_02").rglob("*.png"))
    tracking_test = sum(1 for _ in (data / "canonical/KITTI/Tracking/testing/image_02").rglob("*.png"))
    record = _record(dataset_id="kitti-tracking-official-v1", name="KITTI Tracking", version="official-v1", task="tracking / temporal TTC", data_product_type="official", usage_status="active", owner="Triết + Khang", purpose="Track continuity, trajectory, distance and TTC experiments", planned_models="YOLOv10 winner + ByteTrack; metric-depth + four TTC methods", planned_metrics="HOTA/IDF1/MOTA, ID switches, object-distance MAE, TTC MAE/RMSE", training_role="Official training sequences through project manifests", evaluation_role="Group-disjoint integration validation; official test remains sealed", total_samples=tracking_train + tracking_test, file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="per-frame bbox + track_id + calibration", label_summary="Tracked KITTI object classes", split_summary=f"labeled training frames={tracking_train}; unlabeled test frames={tracking_test}", validation_status="PASS", license_sharing="KITTI research terms; private project access", source_url="https://www.cvlibs.net/datasets/kitti/eval_tracking.php", local_path="canonical/KITTI/Tracking", human_verified=None, blocker="Downloaded package lacks timestamps", next_action="Preserve frame order; report timestamp limitation in TTC experiments", evidence="canonical/Integration manifests; KITTI Tracking devkit")
    add(record, [_split(record.dataset_id, "official_training", tracking_train, labeled_samples=tracking_train, sealed=False), _split(record.dataset_id, "official_test", tracking_test, labeled_samples=0, sealed=True)], [_label(record.dataset_id, label, None, "KITTI label_02", "Tracked object class") for label in ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc", "DontCare")], "No timestamps in downloaded package; official test labels unavailable.", "Integration manifest timestamp_status")

    inv = inventory["CCD"]
    ccd_counts = khang["CCD"]
    record = _record(dataset_id="ccd-project-split-v1", name="Car Crash Dataset (CCD)", version="project split seed 42", task="collision warning stress test", data_product_type="official + project split", usage_status="active", owner="Khang", purpose="Qualitative/temporal accident and risk stress testing", planned_models="Full perception pipeline + TTC/risk methods", planned_metrics="Warning precision/recall, lead time, false alarms; not metric-depth accuracy", training_role="2,880 videos", evaluation_role="720 val; 900 official test", total_samples=sum(ccd_counts.values()), file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="video-level crash label + crash metadata", label_summary="normal / crash", split_summary=f"train={ccd_counts['train']}; val={ccd_counts['val']}; test={ccd_counts['test']}", validation_status="PASS", license_sharing="Research use; private project access", source_url="https://doi.org/10.1145/3394171.3413534", local_path="canonical/CCD", human_verified=None, blocker="Not metric-depth ground truth; normal videos overlap BDD100K source domain", next_action="Keep separate from detector benchmark and use as downstream stress test", evidence="canonical/CCD/DATASET_README.md; manifests")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=key == "test") for key, value in ccd_counts.items()], [_label(record.dataset_id, "normal", 3000, "video label", "No crash"), _label(record.dataset_id, "crash", 1500, "video + frame metadata", "Traffic accident")], "CCD is not metric-depth GT and includes BDD100K-sourced normal videos.", "CCD DATASET_README")

    inv = inventory["Integration"]
    integration_test = _count_lines(data / "canonical/Integration/test/manifest.jsonl")
    record = _record(dataset_id="integration-replay-v1", name="Shared Integration Replay", version="v1", task="end-to-end integration", data_product_type="derived split view", usage_status="active", owner="Cả nhóm", purpose="Replay the same frames through lane, detection, tracking, depth and TTC", planned_models="UFLD-R18 + YOLOv10s + ByteTrack + Depth Anything V2 + robust TTC", planned_metrics="Dangerous-event recall, missed-danger rate, false alarms, TTC error, latency", training_role="No direct training", evaluation_role="dev/val for integration; test sealed", total_samples=integration_catalog["dev"] + integration_catalog["val"] + integration_test, file_count=inv["files"], size_bytes=inv["bytes"], annotation_unit="frame manifest joining KITTI image/label/calibration", label_summary="Frame/sequence identity and shared component references", split_summary=f"dev={integration_catalog['dev']}; val={integration_catalog['val']}; sealed test={integration_test}", validation_status="PASS; timestamp unavailable", license_sharing="Derived view; inherits KITTI terms", source_url="https://www.cvlibs.net/datasets/kitti/", local_path="canonical/Integration", human_verified=None, blocker="timebase_ready=false", next_action="Use frame order consistently and do not claim timestamp-derived accuracy", evidence="00_SHARED_INTEGRATION/dataset_catalog.json; integration manifests")
    add(record, [_split(record.dataset_id, "dev", integration_catalog["dev"], labeled_samples=integration_catalog["dev"], sealed=False), _split(record.dataset_id, "val", integration_catalog["val"], labeled_samples=integration_catalog["val"], sealed=False), _split(record.dataset_id, "test", integration_test, labeled_samples=integration_test, sealed=True)], [_label(record.dataset_id, "frame_id", None, "JSONL metadata", "Join key for component artifacts"), _label(record.dataset_id, "track/object labels", None, "KITTI label_02 reference", "Temporal object ground truth")], "No timestamp in source package; sealed test cannot appear in preview.", "Integration dataset catalog")

    bdd_lane_zip = data / "staging/BDD100K_Lane/bdd100k_labels.zip"
    record = _record(dataset_id="bdd100k-lane-marking-audit-v1", name="BDD100K Lane Marking", version="legacy official annotation audit v1", task="lane marking / legal attribute audit", data_product_type="official annotation staging", usage_status="pending", owner="Quân", purpose="Geometry/style pretraining and schema comparison; not legal crossing ground truth", planned_models="Lane parsing auxiliaries; Vietnam Lane Legal schema mapping", planned_metrics="Geometry coverage and lane F1 only", training_role="Not promoted to canonical", evaluation_role="Audit only", total_samples=bdd_lane["frames"], file_count=_zip_file_count(bdd_lane_zip), size_bytes=bdd_lane_zip.stat().st_size, annotation_unit="lane polyline with category/style/direction", label_summary=f"{bdd_lane['lane_labels']} lane objects; no ego_side/crossing_allowed", split_summary="train=70,000; val=10,000; test=20,000", validation_status="AUDIT PASS / SEMANTIC GAP", license_sharing="BDD100K terms; annotation/image payload private", source_url="https://www.bdd100k.com/", local_path="staging/BDD100K_Lane", human_verified=None, blocker="No ego-side or crossing_allowed labels; not legal-semantic GT", next_action="Keep staging; use Vietnam Lane Legal for legal semantics", evidence="staging/audit_output/bdd_lane_audit.json")
    labels = [_label(record.dataset_id, key, value, "BDD poly2d", "Lane category") for key, value in bdd_lane["categories"].items()]
    add(record, [_split(record.dataset_id, key, value, labeled_samples=bdd_lane["frames_with_lane_labels_by_split"][key], sealed=key == "test") for key, value in bdd_lane["frames_by_split"].items()], labels, "Official schema lacks explicit ego-side and crossing permission semantics.", "bdd_lane_audit.json")

    mtsd_zip = data / "staging/MTSD/mtsd_v2_fully_annotated.zip"
    record = _record(dataset_id="mtsd-v2", name="Mapillary Traffic Sign Dataset", version="v2 fully annotated", task="traffic-sign detection", data_product_type="official annotation staging", usage_status="limited-use", owner="Triết", purpose="Rare traffic-sign detection pretraining and candidate screening", planned_models="YOLOv10s P.121 pretraining", planned_metrics="Training diagnostics only for rare-class transfer", training_role="Annotation archive; full image payload not downloaded", evaluation_role="No Vietnam numeric validation", total_samples=mtsd["annotation_files"], file_count=_zip_file_count(mtsd_zip), size_bytes=mtsd_zip.stat().st_size, annotation_unit="traffic-sign bbox", label_summary="MTSD taxonomy; target regulatory--minimum-safe-distance--g1", split_summary=str(mtsd["split_members"]), validation_status="ZIP/AUDIT PASS", license_sharing="CC BY-NC-SA 4.0 + Mapillary Terms", source_url="https://www.mapillary.com/dataset/trafficsign", local_path="staging/MTSD", human_verified=None, blocker="Full image payload absent; numeric value requires manual review", next_action="Use only audited target subset for limited detection pretraining", evidence="staging/audit_output/mtsd_audit.json")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=None, sealed=key == "test") for key, value in mtsd["split_members"].items()], [_label(record.dataset_id, mtsd["target_label"], mtsd["target_instances"], "MTSD bbox", "Minimum safe distance sign class")], "Annotation-only locally; cannot preview representative full-dataset images.", "mtsd_audit.json")

    subset_root = data / "staging/MTSD/p121_candidates"
    subset_files, subset_bytes = _tree_stats(subset_root)
    record = _record(dataset_id="mtsd-p121-subset-v1", name="MTSD P.121 Candidate Subset", version="audit-v1", task="P.121 rare-class detection", data_product_type="audited subset", usage_status="limited-use", owner="Triết", purpose="Rare-class detection pretraining/screening only", planned_models="YOLOv10s P.121 pretraining", planned_metrics="No final accuracy claim; inspect detection transfer only", training_role="23 train images / 28 instances", evaluation_role="2 val images / 5 instances; not numeric GT", total_samples=mtsd["target_images"], file_count=subset_files, size_bytes=subset_bytes, annotation_unit="bbox + geolocation audit", label_summary="33 P.121-like instances; numeric value unverified", split_summary="train=23 images; val=2 images", validation_status="AUDIT PASS / NUMERIC GT FAIL", license_sharing="CC BY-NC-SA 4.0 + Mapillary Terms", source_url="https://www.mapillary.com/dataset/trafficsign", local_path="staging/MTSD/p121_candidates", human_verified=None, blocker="0 qualified Vietnam numeric samples", next_action="Do not reduce real Vietnam 250-image collection target", evidence="mtsd_p121_extended_audit.json; p121_candidates/manifest.json")
    add(record, [_split(record.dataset_id, "train", 23, labeled_samples=23, instances=28, sealed=False), _split(record.dataset_id, "val", 2, labeled_samples=2, instances=5, sealed=False)], [_label(record.dataset_id, "P.121 / minimum safe distance", 33, "bbox", "Detection-only; distance value null/unverified")], "One Vietnam candidate is unreadable; zero numeric ground-truth samples.", "mtsd_p121_extended_audit.json")

    traffic_root = data / "staging/Vietnam_Traffic_Signs"
    source_by_ref = {item["ref"]: item for item in traffic_sources}
    traffic_defs = [
        ("vn-traffic-signs-jaydenguyenx-v1", "Vietnamese Traffic Signs Detection and Recognition", "jaydenguyenx/v1", traffic_root / "vietnamese-traffic-signs-detection-and-recognition.zip", source_by_ref["jaydenguyenx/vietnamese-traffic-signs-detection-and-recognition"], traffic_audit["unique_exact_image_contents"], "Unknown", "29-class YOLO detection", "Severe exact-duplicate leakage and unknown license"),
        ("vn-traffic-signs-maitam-v1", "Vietnamese Traffic Signs (maitam)", "Kaggle-v1", traffic_root / "candidates/maitam_vietnamese_traffic_signs.zip", source_by_ref["maitam/vietnamese-traffic-signs"], 3216, "CC BY-SA 4.0 in Kaggle metadata", "52-code detection taxonomy", "P.121 absent from taxonomy"),
        ("vn-traffic-signs-nguyenquyhcmus-v1", "Vietnamese Traffic Sign Crops", "Kaggle-v1", traffic_root / "candidates/nguyenquyhcmus_vietnamese_traffic_signs.zip", source_by_ref["nguyenquyhcmus/vietnamese-traffic-signs"], 5276, "MIT in Kaggle metadata; derivative provenance applies", "39 represented classification classes", "P.121 absent from represented classes"),
    ]
    for dataset_id, name, version, archive_path, source, samples, license_text, label_summary, blocker in traffic_defs:
        record = _record(dataset_id=dataset_id, name=name, version=version, task="Vietnam traffic-sign audit", data_product_type="third-party candidate", usage_status="rejected", owner="Triết", purpose="Audit whether source reduces Vietnam P.121 acquisition target", planned_models="None for P.121 scope", planned_metrics="Audit counts only", training_role="Rejected for P.121 objective", evaluation_role="None", total_samples=samples, file_count=_zip_file_count(archive_path), size_bytes=archive_path.stat().st_size, annotation_unit="bbox or classification crop", label_summary=label_summary, split_summary="Source-defined; not accepted as project benchmark split", validation_status="AUDIT COMPLETE / REJECTED FOR P.121", license_sharing=license_text, source_url="https://www.kaggle.com/datasets/" + source["ref"], local_path=str(archive_path.relative_to(data)), human_verified=None, blocker=blocker, next_action="Retain audit evidence; do not count toward P.121 target", evidence="vietnamese_traffic_sign_candidate_screen.json")
        add(record, [_split(record.dataset_id, "source-defined", samples, labeled_samples=samples, sealed=False)], [_label(record.dataset_id, "P.121", 0, "audit result", "Target class not found")], source["reason"], "vietnamese_traffic_sign_candidate_screen.json")

    for version_name, dataset_id, report, status, next_action in (
        ("synthetic_train", "vietnam-p121-synthetic-v1", p121_v1, "superseded", "Use v2 only; retain v1 provenance"),
        ("synthetic_train_v2", "vietnam-p121-synthetic-v2", p121_v2, "provisional", "Use for pretraining only; collect real validation/test"),
    ):
        root = data / f"staging/Vietnam_P121_CUSTOM/{version_name}"
        files, bytes_count = _tree_stats(root)
        record = _record(dataset_id=dataset_id, name="Vietnam P.121 Synthetic", version=version_name, task="P.121 detection", data_product_type="synthetic derived", usage_status=status, owner="Triết", purpose="Synthetic rare-class detector pretraining", planned_models="YOLOv10s", planned_metrics="Training diagnostics only; no final mAP claim", training_role="Synthetic train only", evaluation_role="None; real val/test missing", total_samples=report["count"], file_count=files, size_bytes=bytes_count, annotation_unit="bbox + distance_value_m", label_summary="P.121 values 20/30/40/50/55/60/70/80/100 m", split_summary=f"train={report['count']}; val=0; test=0", validation_status="VALIDATOR PASS / SYNTHETIC ONLY", license_sharing="Derivative of VNTS CC BY-SA 4.0; retain attribution/share-alike", source_url="https://commons.wikimedia.org/wiki/File:Vietnam_road_sign_P121.svg", local_path=f"staging/Vietnam_P121_CUSTOM/{version_name}", human_verified=False, blocker="No real Vietnam numeric validation or sealed test", next_action=next_action, evidence=f"{version_name}/generation_report.json; validation_report.json")
        add(record, [_split(record.dataset_id, "train", report["count"], labeled_samples=report["count"], sealed=False)], [_label(record.dataset_id, f"distance_value_m={value}", count, "bbox + numeric attribute", "Synthetic P.121 value") for value, count in report["values"].items()], "Synthetic data cannot support final real-world accuracy claims.", f"{version_name}/generation_report.json")

    candidate_manifest = data / "staging/Vietnam_Lane_Legal_CUSTOM/candidate_pool_v2_finalscreening/candidate_pool_manifest.jsonl"
    candidate_rows = _read_jsonl(candidate_manifest)
    candidate_files, candidate_bytes = _manifest_stats(candidate_manifest, candidate_rows)
    record = _record(dataset_id="vietnam-lane-legal-candidate-v2", name="Vietnam Lane Legal Candidate Pool", version="v2 final screening", task="Vietnam lane legal semantics", data_product_type="custom candidate", usage_status="pending", owner="Quân", purpose="Human screening and legal-semantic annotation source", planned_models="Human CVAT workflow; model pre-annotation only", planned_metrics="Future geometry MAE/F1 after approved ground truth", training_role="Not approved for training", evaluation_role="Not sealed; no approved validation/test", total_samples=lane_selection["selected"], file_count=candidate_files, size_bytes=candidate_bytes, annotation_unit="candidate image + screening metadata", label_summary="No approved lane legal labels", split_summary=str(lane_selection["proposed_counts"]), validation_status="PENDING HUMAN SCREENING", license_sharing="VNTS derivative; CC BY-SA 4.0 attribution", source_url="https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs", local_path="staging/Vietnam_Lane_Legal_CUSTOM/candidate_pool_v2_finalscreening", human_verified=False, blocker="1,500 human decisions pending; proposed test is not sealed", next_action="Assign named human reviewers and approve exact 700/150/150", evidence="candidate_pool_v2_finalscreening/selection_report.json; screening.csv")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=0, sealed=False) for key, value in lane_selection["proposed_counts"].items()], [_label(record.dataset_id, "pending lane legal schema", 0, "none", "Awaiting human screening/annotation")], "Filename-based scene grouping is only a proxy; no human-approved annotations.", "selection_report.json; workflow_status.json")

    provisional_manifest = data / "staging/Vietnam_Lane_Legal_CUSTOM/machine_provisional_v1/lane_legal_machine_provisional.jsonl"
    provisional_rows = _read_jsonl(provisional_manifest)
    provisional_files, provisional_bytes = _manifest_stats(provisional_manifest, provisional_rows)
    record = _record(dataset_id="vietnam-lane-legal-machine-provisional-v1", name="Vietnam Lane Legal Machine Provisional", version="v1", task="Vietnam lane geometry/legal attributes", data_product_type="machine-generated provisional", usage_status="provisional", owner="Quân", purpose="Machine-assisted candidate annotation and human review preparation", planned_models="CLRNet-R18 primary + UFLD-R18 review; LaneATT audit", planned_metrics="Model agreement and future human-reviewed geometry/semantic metrics", training_role="Complete manifest is not default training input", evaluation_role="Not human-verified", total_samples=lane_fusion["images"], file_count=provisional_files, size_bytes=provisional_bytes, annotation_unit="lane polyline + conservative attributes", label_summary=str(lane_fusion["quality_tiers"]), split_summary=str(lane_fusion["counts_by_split"]), validation_status="PROVISIONAL VALIDATOR PASS", license_sharing="VNTS derivative; CC BY-SA 4.0 attribution", source_url="https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs", local_path="staging/Vietnam_Lane_Legal_CUSTOM/machine_provisional_v1", human_verified=False, blocker="774 low + 65 unresolved; frozen CULane models show Vietnam domain shift", next_action="Human review all low/unresolved and validate legal semantics", evidence="machine_fusion_report.json; machine_provisional_release_receipt.json")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=key == "test") for key, value in lane_fusion["counts_by_split"].items()], [_label(record.dataset_id, f"quality_tier={key}", value, "lane manifest", "Machine annotation quality tier") for key, value in lane_fusion["quality_tiers"].items()], "Machine geometry is not evidence of human screening or legal-semantic approval.", "machine_provisional_release_receipt.json")

    eligible_manifest = data / "staging/Vietnam_Lane_Legal_CUSTOM/machine_provisional_v1/lane_legal_machine_training_eligible.jsonl"
    eligible_rows = _read_jsonl(eligible_manifest)
    eligible_files, eligible_bytes = _manifest_stats(eligible_manifest, eligible_rows)
    record = _record(dataset_id="vietnam-lane-legal-training-eligible-v1", name="Vietnam Lane Legal Training-Eligible Subset", version="v1", task="Vietnam lane geometry", data_product_type="derived conservative subset", usage_status="provisional", owner="Quân", purpose="Exploratory training subset restricted to high/medium machine tiers", planned_models="Lane-model adaptation experiments", planned_metrics="Exploratory only until human review", training_role="136 train images", evaluation_role="18 val; 7 test rows remain non-human-verified and sealed from preview", total_samples=lane_fusion["training_eligible_images"], file_count=eligible_files, size_bytes=eligible_bytes, annotation_unit="lane polyline", label_summary="High/medium machine tiers only", split_summary=str(lane_fusion["training_eligible_counts_by_split"]), validation_status="STRUCTURAL PASS / NOT HUMAN VERIFIED", license_sharing="VNTS derivative; CC BY-SA 4.0 attribution", source_url="https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs", local_path="staging/Vietnam_Lane_Legal_CUSTOM/machine_provisional_v1/lane_legal_machine_training_eligible.jsonl", human_verified=False, blocker="Small and domain-shifted; no human-approved validation/test", next_action="Treat as exploratory input and replace with human-reviewed subset", evidence=f"eligible manifest SHA-256 {lane_fusion['eligible_output_sha256']}")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=key == "test") for key, value in lane_fusion["training_eligible_counts_by_split"].items()], [_label(record.dataset_id, "high", lane_fusion["quality_tiers"]["high"], "lane manifest", "Strict dual-model agreement"), _label(record.dataset_id, "medium", lane_fusion["quality_tiers"]["medium"], "lane manifest", "Model-derived geometry")], "Training-eligible means machine policy eligible, not human-approved.", f"manifest SHA-256 {lane_fusion['eligible_output_sha256']}")

    audited_root = data / "staging/Vietnam_Lane_Legal_CUSTOM/public_ensemble_audited_v1"
    audited_manifest = audited_root / "lane_legal_machine_provisional.jsonl"
    audited_rows = _read_jsonl(audited_manifest)
    audited_files, audited_bytes = _tree_stats(audited_root)
    audited_split_counts = Counter(str(row.get("proposed_split") or row.get("split")) for row in audited_rows)
    audited_tiers = lane_accuracy_audit["quality_tiers_after"]
    record = _record(dataset_id="vietnam-lane-legal-public-ensemble-audited-v1", name="Vietnam Lane Legal Public Ensemble Audited", version="public-ensemble-audited-v1", task="Vietnam lane geometry/legal attributes", data_product_type="machine ensemble + independent audit", usage_status="provisional", owner="Quân", purpose="Retain full audit history while exposing only conservative geometry for training", planned_models="Public CLRNet/UFLDv2/LaneATT ensemble; independent pixel/geometry audit", planned_metrics="No ground-truth accuracy claim; track audit acceptance and later human geometry agreement", training_role="Full 1,000-row manifest is not training input", evaluation_role="Sealed test preserved; no human-approved evaluation labels", total_samples=len(audited_rows), file_count=audited_files, size_bytes=audited_bytes, annotation_unit="lane polyline + audit verdict + conservative legal attributes", label_summary=str(audited_tiers), split_summary=str(dict(sorted(audited_split_counts.items()))), validation_status="VALIDATOR PASS / 589 AUTOMATED AUDITS / 117 AGENT VISUAL REVIEWS / NOT HUMAN VERIFIED", license_sharing="VNTS derivative; CC BY-SA 4.0 attribution", source_url="https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs", local_path="staging/Vietnam_Lane_Legal_CUSTOM/public_ensemble_audited_v1", human_verified=False, blocker="Only 20 train rows survived the conservative gate; no accepted validation rows; legal semantics remain unknown", next_action="Collect named human review and correct/add a real validation split", evidence="accuracy_audit/final_audit_report.json; agent_visual_decisions.json; validation_report.json")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=key == "test") for key, value in sorted(audited_split_counts.items())], [_label(record.dataset_id, f"quality_tier={key}", value, "lane manifest", "Post-audit machine tier") for key, value in sorted(audited_tiers.items())], "Automated and agent visual review improve precision but do not establish ground-truth accuracy or legal semantics.", "final_audit_report.json; final_accepted_contact.jpg")

    audited_eligible_manifest = audited_root / "lane_legal_machine_training_eligible_trainval.jsonl"
    audited_eligible_rows = _read_jsonl(audited_eligible_manifest)
    audited_eligible_files, audited_eligible_bytes = _manifest_stats(audited_eligible_manifest, audited_eligible_rows)
    audited_eligible_splits = Counter(str(row.get("proposed_split") or row.get("split")) for row in audited_eligible_rows)
    audited_eligible_tiers = Counter(str(row.get("machine_annotation", {}).get("quality_tier")) for row in audited_eligible_rows)
    record = _record(dataset_id="vietnam-lane-legal-audited-training-eligible-v1", name="Vietnam Lane Legal Audited Training-Eligible Subset", version="v1", task="Vietnam lane geometry", data_product_type="strict audited derived subset", usage_status="limited-use", owner="Quân", purpose="High-precision exploratory lane-geometry training after automated and full agent visual filtering", planned_models="Lane-model Vietnam adaptation experiments", planned_metrics="Training diagnostics only; no validation accuracy claim because val=0", training_role=f"{audited_eligible_splits.get('train', 0)} train images", evaluation_role=f"{audited_eligible_splits.get('val', 0)} val images; no sealed test payload", total_samples=len(audited_eligible_rows), file_count=audited_eligible_files, size_bytes=audited_eligible_bytes, annotation_unit="visible painted lane-stripe polyline", label_summary=str(dict(sorted(audited_eligible_tiers.items()))), split_summary=str(dict(sorted(audited_eligible_splits.items()))), validation_status="STRICT AUDIT PASS / AGENT VISUAL ACCEPTED / NOT HUMAN VERIFIED", license_sharing="VNTS derivative; CC BY-SA 4.0 attribution", source_url="https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs", local_path="staging/Vietnam_Lane_Legal_CUSTOM/public_ensemble_audited_v1/lane_legal_machine_training_eligible_trainval.jsonl", human_verified=False, blocker="Only 20 train images and zero validation images; cannot support a trustworthy model metric", next_action="Human-correct more train rows and create a reviewed validation split before model evaluation", evidence=f"manifest SHA-256 {lane_accuracy_audit['training_output_sha256']}; agent_visual_decisions.json")
    add(record, [_split(record.dataset_id, key, value, labeled_samples=value, sealed=False) for key, value in sorted(audited_eligible_splits.items())], [_label(record.dataset_id, key, value, "lane manifest", "Strict audited machine tier") for key, value in sorted(audited_eligible_tiers.items())], "Small train-only subset risks overfitting and has no independent validation split.", "final_audit_report.json; final_accepted_contact.jpg")

    validate_catalog(records)
    missing = set(EXPECTED_DATASET_IDS) - {record.dataset_id for record in records}
    if missing:
        raise ValueError(f"catalog missing expected dataset IDs: {sorted(missing)}")

    split_origins = {
        "kitti-object-project-split-v1": "group-created project split",
        "ccd-project-split-v1": "group-created project split (seed 42)",
        "integration-replay-v1": "group-created derived replay split",
        "vietnam-p121-synthetic-v1": "group-created synthetic train",
        "vietnam-p121-synthetic-v2": "group-created synthetic train",
        "vietnam-lane-legal-candidate-v2": "group-proposed; not approved",
        "vietnam-lane-legal-machine-provisional-v1": "inherited proposed split; machine provisional",
        "vietnam-lane-legal-training-eligible-v1": "derived policy subset",
        "vietnam-lane-legal-public-ensemble-audited-v1": "inherited project split; sealed test unchanged",
        "vietnam-lane-legal-audited-training-eligible-v1": "derived strict audited train/val subset",
    }
    for row in split_rows:
        row["split_origin"] = split_origins.get(row["dataset_id"], row["split_origin"])

    provenance_hashes = {
        "bdd100k-detection-project-v1": inventory["BDD100K"]["hash"],
        "culane-official-v1": inventory["CULane"]["hash"],
        "kitti-depth-selection-v1": inventory["KITTI Depth"]["hash"],
        "kitti-object-project-split-v1": inventory["KITTI Object"]["hash"],
        "kitti-tracking-official-v1": inventory["KITTI Tracking"]["hash"],
        "ccd-project-split-v1": inventory["CCD"]["hash"],
        "integration-replay-v1": inventory["Integration"]["hash"],
        "bdd100k-lane-marking-audit-v1": _sha256(bdd_lane_zip),
        "mtsd-v2": mtsd_extended["archive_sha256"].lower(),
        "mtsd-p121-subset-v1": _sha256(subset_root / "manifest.json"),
        "vn-traffic-signs-jaydenguyenx-v1": traffic_audit["archive_sha256"].lower(),
        "vn-traffic-signs-maitam-v1": _sha256(traffic_root / "candidates/maitam_vietnamese_traffic_signs.zip"),
        "vn-traffic-signs-nguyenquyhcmus-v1": _sha256(traffic_root / "candidates/nguyenquyhcmus_vietnamese_traffic_signs.zip"),
        "vietnam-p121-synthetic-v1": p121_v1["manifest_sha256"],
        "vietnam-p121-synthetic-v2": p121_v2["manifest_sha256"],
        "vietnam-lane-legal-candidate-v2": _sha256(candidate_manifest),
        "vietnam-lane-legal-machine-provisional-v1": lane_receipt["manifest_sha256"],
        "vietnam-lane-legal-training-eligible-v1": lane_fusion["eligible_output_sha256"],
        "vietnam-lane-legal-public-ensemble-audited-v1": lane_accuracy_audit["output_sha256"],
        "vietnam-lane-legal-audited-training-eligible-v1": lane_accuracy_audit["training_output_sha256"],
    }

    previews: list[PreviewCandidate] = []
    previews.extend(_load_bdd_detection_previews(data, preview_per_version))
    previews.extend(_load_culane_previews(data, preview_per_version))
    previews.extend(_load_kitti_depth_previews(data, preview_per_version))
    previews.extend(_load_kitti_object_previews(data, preview_per_version))
    previews.extend(_load_tracking_previews(data, "kitti-tracking-official-v1", preview_per_version))
    previews.extend(_load_ccd_previews(data, preview_per_version))
    previews.extend(_load_tracking_previews(data, "integration-replay-v1", preview_per_version))
    previews.extend(_load_bdd_lane_previews(data, preview_per_version))
    previews.append(PreviewCandidate("mtsd-v2", "annotation-only", "train", False, None, "metadata", "Full image payload not downloaded"))
    previews.extend(_load_mtsd_subset_previews(data, preview_per_version))
    previews.extend(_zip_yolo_previews("vn-traffic-signs-jaydenguyenx-v1", traffic_root / "vietnamese-traffic-signs-detection-and-recognition.zip", ("train_data/images/train/", "train_data/images/val/"), "train_data/classes.txt", preview_per_version))
    previews.extend(_zip_yolo_previews("vn-traffic-signs-maitam-v1", traffic_root / "candidates/maitam_vietnamese_traffic_signs.zip", ("archive/images/",), "archive/classes.txt", preview_per_version))
    previews.extend(_zip_classification_previews("vn-traffic-signs-nguyenquyhcmus-v1", traffic_root / "candidates/nguyenquyhcmus_vietnamese_traffic_signs.zip", "dataset_cropped_for_lenet/", preview_per_version))
    previews.extend(_load_p121_previews(data, "synthetic_train", "vietnam-p121-synthetic-v1", preview_per_version))
    previews.extend(_load_p121_previews(data, "synthetic_train_v2", "vietnam-p121-synthetic-v2", preview_per_version))
    previews.extend(_load_lane_candidates(data, candidate_manifest, "vietnam-lane-legal-candidate-v2", preview_per_version, False))
    previews.extend(_load_lane_candidates(data, provisional_manifest, "vietnam-lane-legal-machine-provisional-v1", preview_per_version, True))
    previews.extend(_load_lane_candidates(data, eligible_manifest, "vietnam-lane-legal-training-eligible-v1", preview_per_version, True))
    previews.extend(_load_lane_candidates(data, audited_manifest, "vietnam-lane-legal-public-ensemble-audited-v1", preview_per_version, True))
    previews.extend(_load_lane_candidates(data, audited_eligible_manifest, "vietnam-lane-legal-audited-training-eligible-v1", preview_per_version, True))

    usage_rows = [_usage(record) for record in records]
    risk_rows = [_risk(record, *risks[record.dataset_id]) for record in records]
    provenance_rows = [_provenance(record, provenance_hashes.get(record.dataset_id)) for record in records]
    return CatalogBundle(records, split_rows, label_rows, usage_rows, risk_rows, provenance_rows, previews)


def generate_catalog(
    *,
    data_root: Path,
    artifact_root: Path,
    upload_packages_root: Path,
    output_path: Path,
    lane_detail_sheet_url: str,
    preview_per_version: int,
) -> dict[str, Any]:
    bundle = build_catalog(data_root=data_root, artifact_root=artifact_root, upload_packages_root=upload_packages_root, preview_per_version=preview_per_version)
    preview_root = output_path.parent / "preview_cache"
    preview_paths: dict[tuple[str, str], Path] = {}
    for index, candidate in enumerate(bundle.previews):
        key = f"{candidate.dataset_id}__{candidate.sample_id}"
        path = preview_root / f"{index:03d}_{key}.jpg"
        render_preview_card(candidate, path)
        preview_paths[(candidate.dataset_id, candidate.sample_id)] = path
    create_catalog_workbook(bundle, preview_paths=preview_paths, output_path=output_path, lane_detail_sheet_url=lane_detail_sheet_url)
    report = {
        "output": str(output_path.resolve()),
        "datasets": len(bundle.records),
        "sheet_names": list(REQUIRED_SHEETS),
        "previews": len(bundle.previews),
        "preview_per_version": preview_per_version,
        "sealed_test_previews": sum(1 for item in bundle.previews if item.sealed or item.split == "test"),
        "human_verified_true": [record.dataset_id for record in bundle.records if record.human_verified is True],
        "file_bytes": output_path.stat().st_size,
    }
    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--upload-packages-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lane-detail-sheet-url", required=True)
    parser.add_argument("--preview-per-version", type=int, default=12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = generate_catalog(
        data_root=args.data_root,
        artifact_root=args.artifact_root,
        upload_packages_root=args.upload_packages_root,
        output_path=args.output,
        lane_detail_sheet_url=args.lane_detail_sheet_url,
        preview_per_version=args.preview_per_version,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
