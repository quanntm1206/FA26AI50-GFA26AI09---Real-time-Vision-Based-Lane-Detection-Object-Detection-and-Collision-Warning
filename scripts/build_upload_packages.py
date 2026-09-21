"""Build private, member-specific ADAS upload packages from canonical data.

Binary payloads can be staged as NTFS hardlinks to avoid duplicating tens of
gigabytes locally. Text metadata is copied so package-specific edits cannot
mutate canonical annotations. Every package uses paths relative to
``ADAS_DATA_ROOT`` and includes a standalone validator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Callable, Iterable, Sequence


DEFAULT_DATA_ROOT = Path(r"E:\Đồ án\data")
DEFAULT_TARGET_ROOT = Path(r"E:\Đồ án\upload_packages")
PACKAGE_NAMES = (
    "00_SHARED_INTEGRATION",
    "01_TRIET_KAGGLE",
    "02_QUAN_CULANE",
    "03_KHANG_DEPTH_TTC",
)
TEXT_SUFFIXES = {
    ".csv", ".json", ".jsonl", ".md", ".m", ".ps1", ".py", ".sh",
    ".txt", ".yaml", ".yml",
}
BDD_CLASSES = (
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.upload-writing")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _json_dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def _iter_files(root: Path) -> Iterable[Path]:
    for directory, directories, files in os.walk(root):
        directories.sort()
        for filename in sorted(files):
            yield Path(directory) / filename


class PackageWriter:
    def __init__(self, root: Path, *, mode: str, hash_mode: str) -> None:
        self.root = root
        self.mode = mode
        self.hash_mode = hash_mode
        self.records: dict[str, dict[str, object]] = {}
        self.created = 0
        self.reused = 0
        root.mkdir(parents=True, exist_ok=True)

    def add_file(
        self,
        source: Path,
        relative_path: str | Path,
        *,
        dataset: str,
        split: str,
        role: str,
    ) -> None:
        if not source.is_file():
            raise FileNotFoundError(source)
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"package path must be relative: {relative}")
        key = relative.as_posix()
        destination = self.root / relative
        prior = self.records.get(key)
        if prior:
            if Path(str(prior["source_path"])) != source:
                raise FileExistsError(f"two sources map to {key}")
            return

        destination.parent.mkdir(parents=True, exist_ok=True)
        strategy = "copy" if source.suffix.lower() in TEXT_SUFFIXES else self.mode
        transfer = strategy
        if destination.exists():
            if destination.stat().st_size != source.stat().st_size:
                raise FileExistsError(f"size mismatch for existing package file: {destination}")
            if strategy == "hardlink":
                if not os.path.samefile(source, destination):
                    raise FileExistsError(f"existing binary is not the expected hardlink: {destination}")
            elif sha256_file(source) != sha256_file(destination):
                raise FileExistsError(f"content mismatch for existing package file: {destination}")
            transfer = "existing"
            self.reused += 1
        elif strategy == "hardlink":
            try:
                os.link(source, destination)
                transfer = "hardlink"
            except OSError:
                shutil.copy2(source, destination)
                transfer = "copy_fallback"
            self.created += 1
        else:
            temporary = destination.with_name(f".{destination.name}.upload-copying")
            shutil.copy2(source, temporary)
            temporary.replace(destination)
            transfer = "copy"
            self.created += 1

        self.records[key] = {
            "relative_path": key,
            "size_bytes": destination.stat().st_size,
            "source_path": str(source),
            "dataset": dataset,
            "split": split,
            "role": role,
            "transfer_mode": transfer,
        }
        if len(self.records) % 10000 == 0:
            print(f"[{self.root.name}] staged {len(self.records):,} files", flush=True)

    def add_tree(
        self,
        source_root: Path,
        destination_root: str | Path,
        *,
        dataset: str,
        split: str,
        role: str,
        include: Callable[[Path], bool] | None = None,
    ) -> None:
        if not source_root.is_dir():
            raise FileNotFoundError(source_root)
        destination_base = Path(destination_root)
        for source in _iter_files(source_root):
            relative = source.relative_to(source_root)
            if include and not include(relative):
                continue
            self.add_file(
                source,
                destination_base / relative,
                dataset=dataset,
                split=split,
                role=role,
            )

    def write_text(self, relative_path: str | Path, content: str) -> None:
        _atomic_write(self.root / relative_path, content)

    def write_json(self, relative_path: str | Path, value: object) -> None:
        self.write_text(relative_path, _json_dump(value))

    def finalize(self, *, datasets: dict[str, object], mount_points: list[str]) -> dict[str, object]:
        self.write_json("mount_points.json", {"mount_points": mount_points})
        self.write_text("verify_data.py", VERIFY_SCRIPT)
        self.write_text("prepare_member_view.py", PREPARE_VIEW_SCRIPT)

        inventory_path = self.root / "package_inventory.csv"
        with inventory_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "relative_path", "size_bytes", "source_path", "dataset",
                    "split", "role", "transfer_mode",
                ),
            )
            writer.writeheader()
            writer.writerows(self.records[key] for key in sorted(self.records))

        structural = hashlib.sha256()
        for key in sorted(self.records):
            record = self.records[key]
            structural.update(f"{key}\0{record['size_bytes']}\n".encode("utf-8"))

        summary = {
            "status": "READY_FOR_PRIVATE_UPLOAD",
            "package": self.root.name,
            "datasets": datasets,
            "mount_points": mount_points,
            "payload_file_count": len(self.records),
            "payload_size_bytes": sum(int(record["size_bytes"]) for record in self.records.values()),
            "structural_sha256": structural.hexdigest(),
            "staging_mode": self.mode,
            "content_hash_scope": self.hash_mode,
            "source_untouched": True,
        }
        self.write_json("package_summary.json", summary)
        self.write_json("UPLOAD_READY.json", {"status": summary["status"], "package": self.root.name})

        hash_lines = [f"# scope={self.hash_mode}"]
        if self.hash_mode != "none":
            files = [path for path in _iter_files(self.root) if path.name != "SHA256SUMS.txt"]
            if self.hash_mode == "critical":
                files = [path for path in files if path.suffix.lower() in TEXT_SUFFIXES]
            for index, path in enumerate(files, 1):
                hash_lines.append(f"{sha256_file(path)}  {path.relative_to(self.root).as_posix()}")
                if index % 10000 == 0:
                    print(f"[{self.root.name}] hashed {index:,}/{len(files):,} files", flush=True)
        self.write_text("SHA256SUMS.txt", "\n".join(hash_lines) + "\n")
        return summary


def verify_package(package_root: Path, *, full: bool) -> dict[str, object]:
    package_root = Path(package_root)
    inventory = package_root / "package_inventory.csv"
    if not inventory.is_file():
        raise FileNotFoundError(inventory)
    checked = 0
    with inventory.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            path = package_root / row["relative_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.stat().st_size != int(row["size_bytes"]):
                raise ValueError(f"size mismatch: {path}")
            checked += 1
    hashes_checked = 0
    if full:
        sums = package_root / "SHA256SUMS.txt"
        if not sums.is_file():
            raise FileNotFoundError(sums)
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            expected, relative = line.split("  ", 1)
            path = package_root / relative
            if sha256_file(path) != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")
            hashes_checked += 1
    return {"status": "READY", "files_checked": checked, "hashes_checked": hashes_checked}


def _common_package_files(writer: PackageWriter, *, readme: str, catalog: dict[str, object]) -> None:
    writer.write_text("README_START_HERE.md", readme.strip() + "\n")
    writer.write_json("dataset_catalog.json", catalog)


def build_triet_package(
    data_root: Path,
    package_root: Path,
    *,
    mode: str = "hardlink",
    hash_mode: str = "all",
) -> dict[str, object]:
    data_root = Path(data_root)
    bdd = data_root / "canonical" / "BDD100K"
    writer = PackageWriter(Path(package_root), mode=mode, hash_mode=hash_mode)
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        manifest_path = bdd / "yolo" / split / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = []
        for item in manifest["images"]:
            image_name = item["image"]
            label_name = Path(item["label"]).name
            image_rel = Path("canonical/BDD100K/images/100k") / split / image_name
            label_rel = Path("canonical/BDD100K/labels/100k") / split / label_name
            writer.add_file(
                bdd / "images" / "100k" / split / image_name,
                image_rel,
                dataset="BDD100K",
                split=split,
                role="image",
            )
            writer.add_file(
                bdd / "yolo" / split / "labels" / label_name,
                label_rel,
                dataset="BDD100K",
                split=split,
                role="yolo_label",
            )
            rows.append({
                "box_count": item.get("box_count"),
                "dataset": "BDD100K Detection",
                "image": image_rel.as_posix(),
                "label": label_rel.as_posix(),
                "labeled": True,
                "split": split,
            })
        writer.write_text(
            Path("canonical/BDD100K/manifests") / f"{split}.jsonl",
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        )
        report = bdd / "yolo" / split / "report.json"
        if report.exists():
            writer.add_file(
                report,
                Path("canonical/BDD100K/yolo") / split / "report.json",
                dataset="BDD100K",
                split=split,
                role="conversion_report",
            )
        counts[split] = len(rows)

    names = "\n".join(f"  {index}: \"{name}\"" for index, name in enumerate(BDD_CLASSES))
    writer.write_text(
        "bdd100k.yaml",
        "path: canonical/BDD100K\n"
        "train: images/100k/train\n"
        "val: images/100k/val\n"
        "names:\n" + names + "\n",
    )
    writer.write_text(
        "KAGGLE_UPLOAD.md",
        """# Upload Kaggle private

1. Tạo **private Kaggle Dataset** từ toàn bộ folder này; không public dataset.
2. Không upload BDD100K test unlabeled vì không dùng cho training.
3. Mount package này và `00_SHARED_INTEGRATION` trong notebook.
4. Chạy `verify_data.py`; chỉ train khi nhận `READY`.
5. Dùng `prepare_member_view.py` nếu cần hợp nhất hai package dưới một `ADAS_DATA_ROOT`.

Không dùng `dataset-metadata.json` tự sinh khi chưa khóa Kaggle account/slug; upload qua UI để tránh schema hoặc ID sai.
""",
    )
    readme = f"""# START HERE — Triết

## Dùng dữ liệu nào?

- Train detector: BDD100K `train` **{counts['train']:,} labeled images**.
- Tune/evaluate detector: BDD100K `val` **{counts['val']:,} labeled images**.
- Không dùng BDD100K test unlabeled để tune hoặc báo local metric.
- ByteTrack/full pipeline: mount thêm package `00_SHARED_INTEGRATION`.

## Kiểm tra trước khi train

```bash
python verify_data.py --root .
```

Kaggle: đặt package root theo `/kaggle/input/<private-dataset-slug>` hoặc tạo merged view bằng `prepare_member_view.py`.
YOLO data config: `bdd100k.yaml`. Class order đã khóa, không sửa.

## Notebook và hướng dẫn

Đọc `Phân chia/Triết/README.md` trong source bundle. Train YOLOv10n/s/m cùng split, 640x640 và fairness protocol đã khóa.
"""
    datasets = {"BDD100K": {"train_labeled": counts["train"], "val_labeled": counts["val"], "test_included": False}}
    _common_package_files(
        writer,
        readme=readme,
        catalog={
            "member": "Triết",
            "specialist": "Detection/Tracking",
            "required_packages": ["01_TRIET_KAGGLE", "00_SHARED_INTEGRATION"],
            "datasets": datasets,
        },
    )
    return writer.finalize(datasets=datasets, mount_points=["canonical/BDD100K"])


def _integration_rows(data_root: Path, split: str) -> list[dict[str, object]]:
    path = data_root / "canonical" / "Integration" / split / "manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_shared_package(
    data_root: Path,
    package_root: Path,
    *,
    mode: str = "hardlink",
    hash_mode: str = "all",
) -> dict[str, object]:
    data_root = Path(data_root)
    writer = PackageWriter(Path(package_root), mode=mode, hash_mode=hash_mode)
    counts = {}
    sequences: dict[str, list[str]] = {}
    for split in ("dev", "val"):
        rows = _integration_rows(data_root, split)
        counts[split] = len(rows)
        sequences[split] = sorted({str(row["sequence_id"]) for row in rows})
        for row in rows:
            for field, role in (("image", "image"), ("label", "tracking_label"), ("calibration", "calibration")):
                relative = Path(str(row[field]))
                writer.add_file(
                    data_root / relative,
                    relative,
                    dataset="KITTI Tracking",
                    split=split,
                    role=role,
                )
        writer.write_text(
            Path("canonical/Integration") / split / "manifest.jsonl",
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        )

    devkit = data_root / "canonical" / "KITTI" / "Tracking" / "devkit"
    if devkit.exists():
        writer.add_tree(
            devkit,
            "canonical/KITTI/Tracking/devkit",
            dataset="KITTI Tracking",
            split="shared",
            role="official_devkit",
        )
    writer.write_json(
        "canonical/Integration/summary.json",
        {
            "dev_frames": counts["dev"],
            "val_frames": counts["val"],
            "dev_sequences": sequences["dev"],
            "val_sequences": sequences["val"],
            "test_included": False,
            "timestamp_status": "not_in_downloaded_package",
        },
    )
    writer.write_text(
        "configs/timebase.template.yaml",
        "# KH-07 must replace null using an authoritative timestamp/frequency source.\n"
        "dt_s: null\n"
        "source: null\n"
        "timestamp_status: not_in_downloaded_package\n",
    )
    writer.write_text(
        "frozen_checkpoints/README.md",
        "# Frozen checkpoints\n\n"
        "Data package đã sẵn sàng, nhưng checkpoints chưa được bundle cho đến khi SH-05 khóa official source, revision, license và SHA-256.\n",
    )
    writer.write_text(
        "SEALED_TEST_NOTICE.md",
        "# Test split không nằm trong package này\n\n"
        "Integration test được giữ tại máy quản lý dữ liệu và chỉ phát sau khi candidate/config đã khóa. Không tự lấy test từ canonical source để tuning.\n",
    )
    datasets = {"Integration": {"dev": counts["dev"], "val": counts["val"], "test_included": False}}
    readme = f"""# START HERE — Shared Integration

Package dùng chung cho cả Triết, Quân và Khang.

- Dev: {counts['dev']:,} frames — smoke, debugging và threshold development.
- Val: {counts['val']:,} frames — model/stack selection.
- Test: không được upload trước final evaluation.
- `timestamp_seconds` hiện là `null`; không báo TTC theo giây trước khi KH-07 khóa `dt_s` và provenance.

```bash
python verify_data.py --root .
```

Mount package này cùng package cá nhân, sau đó dùng `prepare_member_view.py` để tạo một `ADAS_DATA_ROOT` thống nhất.
"""
    _common_package_files(
        writer,
        readme=readme,
        catalog={
            "member": "Cả nhóm",
            "purpose": "Full-pipeline replay and integration validation",
            "datasets": datasets,
            "timebase_ready": False,
        },
    )
    return writer.finalize(
        datasets=datasets,
        mount_points=["canonical/Integration", "canonical/KITTI/Tracking"],
    )


def build_quan_package(
    data_root: Path,
    package_root: Path,
    *,
    mode: str = "hardlink",
    hash_mode: str = "all",
) -> dict[str, object]:
    data_root = Path(data_root)
    source = data_root / "canonical" / "CULane"
    writer = PackageWriter(Path(package_root), mode=mode, hash_mode=hash_mode)
    writer.add_tree(
        source,
        "canonical/CULane",
        dataset="CULane",
        split="official",
        role="lane_dataset",
    )
    counts = {
        "train": _line_count(source / "manifests" / "train.jsonl"),
        "val": _line_count(source / "manifests" / "val.jsonl"),
        "test": _line_count(source / "manifests" / "test.jsonl"),
    }
    datasets = {"CULane": counts}
    readme = f"""# START HERE — Quân

## Dùng dữ liệu nào?

- Train: CULane official train {counts['train']:,} samples.
- Tune/screen: official val {counts['val']:,} samples.
- Official test {counts['test']:,} samples: không tune; chỉ chạy khi candidate/config đã khóa.
- Full pipeline: tải thêm `00_SHARED_INTEGRATION`.

```powershell
$env:ADAS_DATA_ROOT = '<merged-data-root>'
python verify_data.py --root .
```

Không random-resplit, đổi evaluator hoặc public redistribution. Đọc `Phân chia/Quân/README.md` trong source bundle trước khi train.
"""
    _common_package_files(
        writer,
        readme=readme,
        catalog={
            "member": "Quân",
            "specialist": "Lane Detection and final integration",
            "required_packages": ["02_QUAN_CULANE", "00_SHARED_INTEGRATION"],
            "datasets": datasets,
        },
    )
    return writer.finalize(datasets=datasets, mount_points=["canonical/CULane"])


def _add_if_exists(
    writer: PackageWriter,
    source: Path,
    destination: str,
    *,
    dataset: str,
    split: str,
    role: str,
) -> None:
    if source.is_dir():
        writer.add_tree(source, destination, dataset=dataset, split=split, role=role)
    elif source.is_file():
        writer.add_file(source, destination, dataset=dataset, split=split, role=role)


def build_khang_package(
    data_root: Path,
    package_root: Path,
    *,
    mode: str = "hardlink",
    hash_mode: str = "all",
) -> dict[str, object]:
    data_root = Path(data_root)
    canonical = data_root / "canonical"
    writer = PackageWriter(Path(package_root), mode=mode, hash_mode=hash_mode)

    depth = canonical / "KITTI" / "Depth"
    _add_if_exists(writer, depth / "depth_devkit", "canonical/KITTI/Depth/depth_devkit", dataset="KITTI Depth", split="val", role="official_devkit")
    _add_if_exists(writer, depth / "depth_selection" / "val_selection_cropped", "canonical/KITTI/Depth/depth_selection/val_selection_cropped", dataset="KITTI Depth", split="val", role="depth_eval")
    for filename in ("depth_train.jsonl", "depth_val.jsonl"):
        _add_if_exists(writer, depth / "manifests" / filename, f"canonical/KITTI/Depth/manifests/{filename}", dataset="KITTI Depth", split="metadata", role="manifest")

    object_root = canonical / "KITTI" / "Object"
    _add_if_exists(writer, object_root / "training", "canonical/KITTI/Object/training", dataset="KITTI Object", split="project_train_val", role="object_ground_truth")
    for filename in ("object_train.jsonl", "object_val.jsonl"):
        _add_if_exists(writer, object_root / "manifests" / filename, f"canonical/KITTI/Object/manifests/{filename}", dataset="KITTI Object", split="metadata", role="manifest")

    ccd = canonical / "CCD"
    if ccd.exists():
        writer.add_tree(ccd, "canonical/CCD", dataset="CCD", split="official", role="qualitative_risk_stress")

    counts = {
        "KITTI Depth": {
            "train_pairs": _line_count(depth / "manifests" / "depth_train.jsonl"),
            "labeled_val": _line_count(depth / "manifests" / "depth_val.jsonl"),
            "unlabeled_test_included": False,
        },
        "KITTI Object": {
            "project_train": _line_count(object_root / "manifests" / "object_train.jsonl"),
            "project_val": _line_count(object_root / "manifests" / "object_val.jsonl"),
            "unlabeled_test_included": False,
        },
        "CCD": {
            "train": _line_count(ccd / "manifests" / "train.jsonl"),
            "val": _line_count(ccd / "manifests" / "val.jsonl"),
            "test": _line_count(ccd / "manifests" / "test.jsonl"),
        },
    }
    readme = f"""# START HERE — Khang

## Dùng dữ liệu nào?

- KITTI Depth: **0 training pairs**, {counts['KITTI Depth']['labeled_val']:,} labeled validation; chỉ benchmark official pretrained checkpoints.
- KITTI Object: project train/val dùng object-distance evaluation.
- CCD: qualitative risk/failure stress-test, không phải metric-depth ground truth.
- KITTI Tracking và full pipeline: lấy từ package `00_SHARED_INTEGRATION`.

```powershell
$env:ADAS_DATA_ROOT = '<merged-data-root>'
python verify_data.py --root .
```

Trước TTC metric phải khóa `dt_s` trong shared `configs/timebase.template.yaml`. Đọc `Phân chia/Khang/README.md` trong source bundle.
"""
    _common_package_files(
        writer,
        readme=readme,
        catalog={
            "member": "Khang",
            "specialist": "Metric Depth/TTC",
            "required_packages": ["03_KHANG_DEPTH_TTC", "00_SHARED_INTEGRATION"],
            "datasets": counts,
            "depth_finetune_allowed": False,
        },
    )
    return writer.finalize(
        datasets=counts,
        mount_points=["canonical/KITTI/Depth", "canonical/KITTI/Object", "canonical/CCD"],
    )


def _root_readme(summaries: dict[str, object]) -> str:
    table = []
    for package in PACKAGE_NAMES:
        summary = summaries[package]
        size_gib = int(summary["payload_size_bytes"]) / (1024 ** 3)
        table.append(f"| `{package}` | {int(summary['payload_file_count']):,} | {size_gib:.2f} GiB | Private only |")
    return """# FA26AI71 private upload packages

Không upload nguyên `E:\\Đồ án\\data`. Mỗi thành viên tải package chuyên sâu của mình và `00_SHARED_INTEGRATION`.

| Package | Payload files | Payload size | Sharing |
|---|---:|---:|---|
""" + "\n".join(table) + """

## Phân công

- Triết: `01_TRIET_KAGGLE` + `00_SHARED_INTEGRATION`.
- Quân: `02_QUAN_CULANE` + `00_SHARED_INTEGRATION`.
- Khang: `03_KHANG_DEPTH_TTC` + `00_SHARED_INTEGRATION`.

## Quy trình duy nhất

1. Upload package ở chế độ private.
2. Thành viên tải/mount đúng hai package được giao.
3. Chạy `python verify_data.py --root <package-root>` cho từng package.
4. Chạy `prepare_member_view.py --package-root <member-root> --package-root <shared-root> --output <data-root>`.
5. Đặt `ADAS_DATA_ROOT=<data-root>` và chạy notebook smoke trước training.

## Cảnh báo

- Binary payload trong staging này dùng NTFS hardlink để tiết kiệm dung lượng. Không sửa ảnh/video/mask trong `upload_packages`; thay đổi nội dung hardlink có thể ảnh hưởng canonical source.
- Text labels/manifests được copy riêng.
- Không upload folder `_SEALED_TEST_DO_NOT_UPLOAD`.
- `SHA256SUMS.txt` ghi rõ phạm vi hash; `verify_data.py --full` kiểm tra content hashes.
- CULane/BDD/KITTI/CCD chỉ được chia sẻ private theo quyền truy cập của nhóm.
"""


def build_all_packages(
    data_root: Path,
    target_root: Path,
    *,
    mode: str,
    hash_mode: str,
) -> dict[str, object]:
    data_root = Path(data_root).resolve()
    target_root = Path(target_root)
    if not (data_root / "canonical").is_dir():
        raise FileNotFoundError(data_root / "canonical")
    if target_root.exists():
        raise FileExistsError(f"target already exists; refusing to overwrite: {target_root}")
    staging = target_root.with_name(f"{target_root.name}.building")
    staging.mkdir(parents=True, exist_ok=True)

    builders = (
        ("00_SHARED_INTEGRATION", build_shared_package),
        ("01_TRIET_KAGGLE", build_triet_package),
        ("02_QUAN_CULANE", build_quan_package),
        ("03_KHANG_DEPTH_TTC", build_khang_package),
    )
    summaries: dict[str, object] = {}
    for name, builder in builders:
        print(f"Building {name}...", flush=True)
        summaries[name] = builder(data_root, staging / name, mode=mode, hash_mode=hash_mode)
        result = verify_package(staging / name, full=hash_mode != "none")
        print(f"{name}: {json.dumps(result)}", flush=True)

    sealed = staging / "_SEALED_TEST_DO_NOT_UPLOAD"
    sealed.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        data_root / "canonical" / "Integration" / "test" / "manifest.jsonl",
        sealed / "Integration_test_manifest.jsonl",
    )
    _atomic_write(
        sealed / "README.md",
        "# DO NOT UPLOAD\n\nIntegration test is sealed until stack/config selection is frozen.\n",
    )
    _atomic_write(staging / "README.md", _root_readme(summaries))
    _atomic_write(staging / "package_index.json", _json_dump(summaries))
    _atomic_write(staging / "prepare_member_view.py", PREPARE_VIEW_SCRIPT)
    _atomic_write(
        staging / "UPLOAD_CHECKLIST.md",
        """# Upload checklist

- [ ] Chỉ upload `00` và package đúng thành viên.
- [ ] Quyền truy cập private/restricted.
- [ ] Sau upload chạy quick verification.
- [ ] Sau download/mount chạy `verify_data.py --full` nếu package có full hashes.
- [ ] Không upload `_SEALED_TEST_DO_NOT_UPLOAD`.
- [ ] Không đổi official split, annotation hoặc class order.
- [ ] Chỉ train sau khi validator in `READY`.
""",
    )
    staging.replace(target_root)
    return summaries


VERIFY_SCRIPT = r'''#!/usr/bin/env python3
import argparse
import csv
import hashlib
from pathlib import Path

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify(root, full=False):
    inventory = root / "package_inventory.csv"
    if not inventory.is_file():
        raise FileNotFoundError(inventory)
    checked = 0
    with inventory.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            path = root / row["relative_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.stat().st_size != int(row["size_bytes"]):
                raise ValueError(f"size mismatch: {path}")
            checked += 1
    hashes = 0
    if full:
        for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            expected, relative = line.split("  ", 1)
            path = root / relative
            if sha256_file(path) != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")
            hashes += 1
    print(f"READY files={checked} hashes={hashes}")

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--full", action="store_true")
args = parser.parse_args()
verify(args.root.resolve(), full=args.full)
'''


PREPARE_VIEW_SCRIPT = r'''#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import subprocess

def link_directory(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve() == source.resolve():
            return
        raise FileExistsError(f"mount conflict: {destination}")
    try:
        os.symlink(source, destination, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(destination), str(source)],
            check=True,
            capture_output=True,
            text=True,
        )

parser = argparse.ArgumentParser()
parser.add_argument("--package-root", type=Path, action="append", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
output = args.output.resolve()
for package in args.package_root:
    package = package.resolve()
    config = json.loads((package / "mount_points.json").read_text(encoding="utf-8"))
    for relative in config["mount_points"]:
        link_directory(package / relative, output / relative)
print(f"ADAS_DATA_ROOT={output}")
'''


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    parser.add_argument("--mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--hash-mode", choices=("all", "critical", "none"), default="all")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summaries = build_all_packages(
        args.data_root,
        args.target_root,
        mode=args.mode,
        hash_mode=args.hash_mode,
    )
    # Keep the final receipt printable in legacy Windows code pages even when
    # the target path contains Vietnamese characters.
    print(json.dumps({"status": "READY", "target_root": str(args.target_root), "packages": list(summaries)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
