"""Publish prepared ADAS datasets into one canonical, resumable data root.

The source data is copy-only. Existing destination files are accepted only when
their byte sizes match, so interrupted runs can resume without silently
overwriting a different dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_track_data import extract_selected_zip, sha256_file


DEFAULT_PREPARED_ROOT = ROOT / "Data" / "Phân chia"
DEFAULT_RAW_ROOT = ROOT / "Data"
DEFAULT_TARGET_ROOT = Path(r"E:\Đồ án\data")
TRACKING_ARCHIVES = {
    "data_depth_selection.zip": "tracking_images",
    "data_tracking_calib.zip": "tracking_calibration",
    "data_tracking_label_2.zip": "tracking_labels",
    "devkit_tracking.zip": "tracking_devkit",
}
SOURCE_ARCHIVE_RELATIVE_PATHS = (
    "archive.zip",
    "driver_23_30frame-005.tar.gz",
    "driver_100_30frame.tar.gz",
    "driver_161_90frame-002.tar.gz",
    "driver_182_30frame-006.tar.gz",
    "driver_193_90frame-004.tar.gz",
    "CULane-20260914T123959Z-1-003.zip",
    "CULane-20260914T123959Z-1-007.zip",
    "KITTI/data_depth_selection.zip",
    "KITTI/devkit_depth.zip",
    "data_object_image_2.zip",
    "KITTI/data_object_label_2.zip",
    "KITTI/data_object_calib.zip",
    "CarCrash-20260914T131801Z-1-002.zip",
    "Normal-001.zip",
    "KITTI Tracking/data_depth_selection.zip",
    "KITTI Tracking/data_tracking_calib.zip",
    "KITTI Tracking/data_tracking_label_2.zip",
    "KITTI Tracking/devkit_tracking.zip",
)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.adas-copying")
    with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=8 * 1024 * 1024)
    if temporary.stat().st_size != source.stat().st_size:
        raise OSError(f"incomplete copy: {source} -> {destination}")
    shutil.copystat(source, temporary)
    temporary.replace(destination)


def copy_tree_resumable(source: str | Path, destination: str | Path) -> dict[str, int]:
    """Copy a tree without overwriting a destination file of a different size."""
    source_root = Path(source)
    destination_root = Path(destination)
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    copied = skipped = bytes_copied = 0
    for source_file in sorted(path for path in source_root.rglob("*") if path.is_file()):
        relative = source_file.relative_to(source_root)
        destination_file = destination_root / relative
        if destination_file.exists():
            if not destination_file.is_file() or destination_file.stat().st_size != source_file.stat().st_size:
                raise FileExistsError(f"destination size mismatch: {destination_file}")
            skipped += 1
            continue
        _atomic_copy(source_file, destination_file)
        copied += 1
        bytes_copied += source_file.stat().st_size
    return {"copied": copied, "skipped": skipped, "bytes_copied": bytes_copied}


def _copy_matching(source_root: Path, destination_root: Path, patterns: Iterable[str]) -> dict[str, int]:
    copied = skipped = bytes_copied = 0
    files: set[Path] = set()
    for pattern in patterns:
        files.update(path for path in source_root.glob(pattern) if path.is_file())
    for source_file in sorted(files):
        destination_file = destination_root / source_file.name
        if destination_file.exists():
            if destination_file.stat().st_size != source_file.stat().st_size:
                raise FileExistsError(f"destination size mismatch: {destination_file}")
            skipped += 1
        else:
            _atomic_copy(source_file, destination_file)
            copied += 1
            bytes_copied += source_file.stat().st_size
    return {"copied": copied, "skipped": skipped, "bytes_copied": bytes_copied}


def structural_tree_hash(root: str | Path) -> str:
    """Hash sorted relative paths and byte sizes without rereading large payloads."""
    dataset_root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(item for item in dataset_root.rglob("*") if item.is_file()):
        relative = path.relative_to(dataset_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def hash_source_archives(
    archives: Sequence[str | Path], *, base_root: str | Path
) -> list[dict[str, object]]:
    """Compute content SHA-256 for immutable source archives."""
    root = Path(base_root).resolve()
    rows: list[dict[str, object]] = []
    for value in archives:
        path = Path(value).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(
            {
                "source_path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def write_source_archive_hashes(raw_root: str | Path, target_root: str | Path) -> list[dict[str, object]]:
    raw = Path(raw_root).resolve()
    target = Path(target_root).resolve()
    archives = [raw / relative for relative in SOURCE_ARCHIVE_RELATIVE_PATHS]
    rows = hash_source_archives(archives, base_root=raw)
    with (target / "source_archive_hashes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("source_path", "size_bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _identity_zip_member(name: str) -> Path | None:
    if not name or name.endswith("/"):
        return None
    return Path(*name.split("/"))


def extract_tracking_archives(archive_root: str | Path, destination: str | Path) -> dict[str, dict[str, object]]:
    """Extract the four KITTI Tracking packages and preserve the misnamed source provenance."""
    source_root = Path(archive_root)
    destination_root = Path(destination)
    report: dict[str, dict[str, object]] = {}
    for archive_name, logical_role in TRACKING_ARCHIVES.items():
        archive_path = source_root / archive_name
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        stats = extract_selected_zip(archive_path, destination_root, _identity_zip_member)
        report[archive_name] = {
            "logical_role": logical_role,
            "source_name_preserved": True,
            "size_bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "selected": stats.selected,
            "extracted": stats.extracted,
            "skipped": stats.skipped,
            "bytes_written": stats.bytes_written,
        }
    image_root = destination_root / "training" / "image_02"
    if not image_root.is_dir() or not any(image_root.glob("*/*.png")):
        raise ValueError("the logical tracking image archive did not produce training/image_02 frames")
    return report


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_integration_manifests(
    tracking_root: str | Path, integration_root: str | Path, *, seed: int
) -> dict[str, object]:
    """Create group-disjoint replay manifests; no image payload is copied."""
    tracking = Path(tracking_root)
    integration = Path(integration_root)
    sequence_root = tracking / "training" / "image_02"
    sequences = sorted(path.name for path in sequence_root.iterdir() if path.is_dir())
    if len(sequences) < 3:
        raise ValueError("at least three KITTI Tracking sequences are required")
    shuffled = list(sequences)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * 0.15))
    test_count = max(1, round(len(shuffled) * 0.15))
    split_sequences = {
        "val": sorted(shuffled[:validation_count]),
        "test": sorted(shuffled[validation_count : validation_count + test_count]),
        "dev": sorted(shuffled[validation_count + test_count :]),
    }
    target_root = tracking.parents[2]
    summary: dict[str, object] = {"seed": seed, "payload_files_copied": 0, "splits": {}}
    for split in ("dev", "val", "test"):
        rows: list[dict[str, object]] = []
        for sequence_id in split_sequences[split]:
            frames = sorted((sequence_root / sequence_id).glob("*.png"))
            label = tracking / "training" / "label_02" / f"{sequence_id}.txt"
            calibration = tracking / "training" / "calib" / f"{sequence_id}.txt"
            for frame in frames:
                rows.append(
                    {
                        "calibration": calibration.relative_to(target_root).as_posix() if calibration.is_file() else None,
                        "dataset": "KITTI Tracking",
                        "frame_id": frame.stem,
                        "frame_index": int(frame.stem),
                        "image": frame.relative_to(target_root).as_posix(),
                        "label": label.relative_to(target_root).as_posix() if label.is_file() else None,
                        "sequence_id": sequence_id,
                        "split": split,
                        "timestamp_seconds": None,
                        "timestamp_status": "not_in_downloaded_package",
                    }
                )
        manifest = integration / split / "manifest.jsonl"
        _write_jsonl(manifest, rows)
        summary["splits"][split] = {
            "frames": len(rows),
            "sequences": split_sequences[split],
            "manifest": manifest.relative_to(target_root).as_posix(),
            "manifest_sha256": sha256_file(manifest),
        }
    demo = integration / "dashcam_demo"
    demo.mkdir(parents=True, exist_ok=True)
    (demo / "README.md").write_text(
        "# Dashcam demo\n\nĐặt video demo có quyền sử dụng tại đây. Video không có unified ground truth chỉ dùng qualitative demo và runtime.\n",
        encoding="utf-8",
    )
    _write_json(integration / "summary.json", summary)
    return summary


def _manifest_line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def _validate_expected_counts(canonical: Path) -> dict[str, object]:
    expected = {
        "BDD100K": {"train": 70000, "val": 10000, "test": 20000},
        "CULane": {"train": 88880, "val": 9675, "test": 34680},
        "KITTI/Depth": {"depth_train": 0, "depth_val": 1000, "depth_test": 500},
        "KITTI/Object": {"object_train": 5985, "object_val": 1496, "object_test": 7518},
        "CCD": {"train": 2880, "val": 720, "test": 900},
    }
    report: dict[str, object] = {}
    for dataset, splits in expected.items():
        manifest_root = canonical / dataset / "manifests"
        actual: dict[str, int] = {}
        for split, expected_count in splits.items():
            path = manifest_root / f"{split}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            actual_count = _manifest_line_count(path)
            if actual_count != expected_count:
                raise ValueError(f"{dataset} {split} count mismatch: {actual_count} != {expected_count}")
            actual[split] = actual_count
        report[dataset] = {"status": "validated", "splits": actual}
    return report


def _copy_prepared_datasets(prepared: Path, canonical: Path) -> dict[str, object]:
    report: dict[str, object] = {}
    report["BDD100K"] = copy_tree_resumable(prepared / "Triết" / "BDD100K", canonical / "BDD100K")
    report["CULane"] = copy_tree_resumable(prepared / "Quân" / "CULane", canonical / "CULane")
    khang = prepared / "Khang"
    depth = canonical / "KITTI" / "Depth"
    report["KITTI_Depth_selection"] = copy_tree_resumable(
        khang / "KITTI" / "depth_selection", depth / "depth_selection"
    )
    report["KITTI_Depth_devkit"] = copy_tree_resumable(
        khang / "KITTI" / "depth_devkit", depth / "depth_devkit"
    )
    report["KITTI_Depth_manifests"] = _copy_matching(
        khang / "KITTI" / "manifests", depth / "manifests", ("depth_*.jsonl",)
    )
    report["KITTI_Object"] = copy_tree_resumable(khang / "KITTI" / "object", canonical / "KITTI" / "Object")
    report["KITTI_Object_manifests"] = _copy_matching(
        khang / "KITTI" / "manifests", canonical / "KITTI" / "Object" / "manifests", ("object_*.jsonl",)
    )
    report["CCD"] = copy_tree_resumable(khang / "CarCrash", canonical / "CCD")
    return report


def _inventory(canonical: Path) -> list[dict[str, object]]:
    datasets = (
        ("BDD100K", canonical / "BDD100K", "ready"),
        ("CULane", canonical / "CULane", "ready"),
        ("KITTI Depth", canonical / "KITTI" / "Depth", "evaluation-only"),
        ("KITTI Object", canonical / "KITTI" / "Object", "ready"),
        ("KITTI Tracking", canonical / "KITTI" / "Tracking", "ready"),
        ("CCD", canonical / "CCD", "ready"),
        ("Integration", canonical / "Integration", "ready"),
    )
    rows: list[dict[str, object]] = []
    for name, path, status in datasets:
        files = [item for item in path.rglob("*") if item.is_file()]
        rows.append(
            {
                "dataset": name,
                "status": status,
                "files": len(files),
                "bytes": sum(item.stat().st_size for item in files),
                "structural_sha256": structural_tree_hash(path),
            }
        )
    return rows


def _write_inventory(target: Path, rows: Sequence[dict[str, object]]) -> None:
    with (target / "dataset_inventory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("dataset", "status", "files", "bytes", "structural_sha256"))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(target / "hash_manifest.json", {row["dataset"]: row for row in rows})


def _copy_member_manifests(canonical: Path, members: Path) -> None:
    assignments = {
        "Triết": (("BDD100K", canonical / "BDD100K" / "manifests"), ("Integration", canonical / "Integration")),
        "Quân": (("CULane", canonical / "CULane" / "manifests"), ("Integration", canonical / "Integration")),
        "Khang": (
            ("KITTI_Depth", canonical / "KITTI" / "Depth" / "manifests"),
            ("KITTI_Object", canonical / "KITTI" / "Object" / "manifests"),
            ("KITTI_Tracking", canonical / "KITTI" / "Tracking"),
            ("CCD", canonical / "CCD" / "manifests"),
            ("Integration", canonical / "Integration"),
        ),
    }
    specialist = {"Triết": "Detection/Tracking", "Quân": "Lane Detection", "Khang": "Metric Depth/TTC"}
    for member, datasets in assignments.items():
        member_root = members / member
        manifest_root = member_root / "manifests"
        manifest_root.mkdir(parents=True, exist_ok=True)
        listed: list[dict[str, str]] = []
        for label, source in datasets:
            listed.append({"dataset": label, "canonical_path": source.as_posix()})
            if source.is_dir():
                for manifest in source.rglob("*.jsonl"):
                    relative_name = f"{label}__{manifest.relative_to(source).as_posix().replace('/', '__')}"
                    _atomic_copy(manifest, manifest_root / relative_name)
        _write_json(member_root / "dataset_assignment.json", {"member": member, "specialist": specialist[member], "datasets": listed})
        (member_root / "README.md").write_text(_member_data_readme(member, specialist[member], listed), encoding="utf-8")
        (member_root / "env.windows.ps1.example").write_text("$env:ADAS_DATA_ROOT = 'E:\\Đồ án\\data'\n", encoding="utf-8")
        (member_root / "env.wsl.sh.example").write_text("export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'\n", encoding="utf-8")


def _member_data_readme(member: str, specialist: str, datasets: Sequence[dict[str, str]]) -> str:
    rows = "\n".join(f"- `{item['dataset']}`: `{item['canonical_path']}`" for item in datasets)
    kaggle = "\n- Trên Kaggle, đặt `ADAS_DATA_ROOT=/kaggle/input/<uploaded-dataset>`." if member == "Triết" else ""
    return f"""# Dataset giao cho {member}

- Component nghiên cứu sâu: **{specialist}**.
- Folder này chỉ chứa manifest và path template, không chứa image/video payload.
{rows}

## Thiết lập

- Windows: `$env:ADAS_DATA_ROOT = 'E:\\Đồ án\\data'`.
- WSL2: `export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'`.{kaggle}

Không resplit, không sửa annotation và không dùng test để tune. Đọc `../../README.md` trước khi train.
"""


def _root_readme(inventory: Sequence[dict[str, object]]) -> str:
    status_rows = "\n".join(
        f"| {row['dataset']} | {row['status']} | {row['files']:,} | {row['bytes'] / (1024 ** 3):.2f} GiB |"
        for row in inventory
    )
    return f"""# Kho dữ liệu FA26AI71

Đây là data root chuẩn của nhóm. Dữ liệu gốc trong repository đồ án vẫn được giữ nguyên; **không được xóa hoặc di chuyển source cũ**.

## Cấu trúc và trạng thái

| Dataset | Trạng thái | Files | Dung lượng |
|---|---|---:|---:|
{status_rows}

- `ready`: có thể bắt đầu workflow được giao.
- `evaluation-only`: có ground truth để benchmark nhưng thiếu training pairs.
- KITTI Depth hiện có 1.000 labeled validation và 500 unlabeled test; không được tuyên bố đã fine-tune.
- BDD100K training list chỉ dùng 69.863 ảnh có annotation; 137 ảnh còn lại bị loại khỏi training list.

## Thành viên

- Triết: BDD100K, KITTI Tracking, Integration; nghiên cứu YOLOv10n/s/m + ByteTrack.
- Quân: CULane, Integration; nghiên cứu Canny-Hough, UFLD, LaneATT, RESA, CLRNet.
- Khang: KITTI Depth/Object/Tracking, CCD, Integration; nghiên cứu ba depth model và bốn TTC methods.

## Đường dẫn

```powershell
$env:ADAS_DATA_ROOT = 'E:\\Đồ án\\data'
```

```bash
export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'
```

Triết khi dùng Kaggle upload BDD100K/manifests theo private Kaggle Dataset, sau đó đặt `ADAS_DATA_ROOT=/kaggle/input/<dataset-name>`. Không upload CULane lên public Drive/Kaggle.

## Kiểm định và provenance

- `copy_validation_report.json`: kết quả copy, split counts và source archive provenance.
- `dataset_inventory.csv`: số file, byte size và structural SHA-256 theo `relative path + size`.
- `hash_manifest.json`: chữ ký cấu trúc của từng dataset.
- `source_archive_hashes.csv`: content SHA-256 của toàn bộ source archives dùng để chuẩn bị dữ liệu.
- `canonical/Integration/*/manifest.jsonl`: integration replay split theo KITTI sequence, không copy payload.
- File tracking images có source name `data_depth_selection.zip`; tên gốc được giữ trong provenance dù nội dung là KITTI Tracking `image_02`.

Không sửa official split, class order, annotation hoặc evaluator. Dashcam không có unified ground truth chỉ được dùng qualitative demo và runtime, không báo joint accuracy.
"""


def relocate_prepared_data(
    prepared_root: str | Path,
    raw_root: str | Path,
    target_root: str | Path,
    *,
    seed: int = 42,
) -> dict[str, object]:
    prepared = Path(prepared_root).resolve()
    raw = Path(raw_root).resolve()
    target = Path(target_root).resolve()
    target.mkdir(parents=True, exist_ok=True)
    canonical = target / "canonical"
    staging = target / ".staging" / "canonical"
    publishing_new = not canonical.exists()
    work_root = staging if publishing_new else canonical
    work_root.mkdir(parents=True, exist_ok=True)

    copy_report = _copy_prepared_datasets(prepared, work_root)
    tracking_report = extract_tracking_archives(raw / "KITTI Tracking", work_root / "KITTI" / "Tracking")
    integration_report = build_integration_manifests(
        work_root / "KITTI" / "Tracking", work_root / "Integration", seed=seed
    )
    validation = _validate_expected_counts(work_root)
    if publishing_new:
        canonical.parent.mkdir(parents=True, exist_ok=True)
        work_root.replace(canonical)

    inventory = _inventory(canonical)
    _write_inventory(target, inventory)
    _copy_member_manifests(canonical, target / "members")
    source_archives = write_source_archive_hashes(raw, target)
    report = {
        "status": "validated",
        "seed": seed,
        "source_prepared_root": str(prepared),
        "source_raw_root": str(raw),
        "target_root": str(target),
        "source_untouched": True,
        "copy": copy_report,
        "tracking_archives": tracking_report,
        "integration": integration_report,
        "validation": validation,
        "inventory": inventory,
        "source_archives": source_archives,
    }
    _write_json(target / "copy_validation_report.json", report)
    (target / "README.md").write_text(_root_readme(inventory), encoding="utf-8")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = relocate_prepared_data(args.prepared_root, args.raw_root, args.target_root, seed=args.seed)
    print(json.dumps({"status": report["status"], "target_root": report["target_root"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
