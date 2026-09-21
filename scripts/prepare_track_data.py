"""Safely prepare the local datasets assigned to Triet, Quan, and Khang.

Raw archives are never moved or deleted. The command extracts only the data
needed by each track, writes deterministic split manifests, and can be resumed
when previously extracted files have the expected byte size.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import re
import shutil
import sys
import tempfile
import tarfile
from typing import Callable, Iterable, Mapping, Sequence
from zipfile import ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_DATA_ROOT = ROOT / "Data"
DEFAULT_OUTPUT_ROOT = DEFAULT_DATA_ROOT / "Phân chia"
BDD_ARCHIVE = "archive.zip"
CCD_ARCHIVE = "CarCrash-20260914T131801Z-1-002.zip"


class ArchiveLayoutError(RuntimeError):
    """Raised when an archive member could escape its destination directory."""


@dataclass(frozen=True, slots=True)
class ExtractionStats:
    selected: int
    extracted: int
    skipped: int
    bytes_written: int


@dataclass(frozen=True, slots=True)
class CcdEntry:
    feature_path: str
    label: int

    def __post_init__(self) -> None:
        path = PurePosixPath(self.feature_path)
        if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
            raise ValueError(f"invalid CCD feature path: {self.feature_path!r}")
        expected = {"positive": 1, "negative": 0}.get(path.parts[0])
        if expected is None or self.label != expected:
            raise ValueError(f"CCD label/path mismatch: {self.feature_path!r}, label={self.label}")

    @property
    def video_path(self) -> str:
        category = "crash" if self.label == 1 else "normal"
        return (PurePosixPath("videos") / category / PurePosixPath(self.feature_path).with_suffix(".mp4").name).as_posix()


Selector = Callable[[str], str | Path | None]


def _safe_relative_path(value: str | Path) -> Path:
    raw = str(value)
    normalized = raw.replace("\\", "/")
    posix = PurePosixPath(normalized)
    if (
        not normalized
        or posix.is_absolute()
        or PureWindowsPath(raw).drive
        or any(part in {"", ".", ".."} for part in posix.parts)
    ):
        raise ArchiveLayoutError(f"unsafe archive member target: {raw!r}")
    return Path(*posix.parts)


def _is_zip_symlink(info: ZipInfo) -> bool:
    return ((info.external_attr >> 16) & 0o170000) == 0o120000


def _os_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name != "nt" or resolved.startswith("\\\\?\\"):
        return resolved
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


def _path_exists(path: Path) -> bool:
    return os.path.exists(_os_path(path))


def _path_is_file(path: Path) -> bool:
    return os.path.isfile(_os_path(path))


def _path_size(path: Path) -> int:
    return os.path.getsize(_os_path(path))


def _atomic_copy_stream(source, destination: Path, expected_size: int) -> None:
    os.makedirs(_os_path(destination.parent), exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with open(_os_path(temporary), "wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        actual_size = _path_size(temporary)
        if actual_size != expected_size:
            raise OSError(
                f"incomplete extraction for {destination}: expected {expected_size} bytes, got {actual_size}"
            )
        os.replace(_os_path(temporary), _os_path(destination))
    finally:
        if _path_exists(temporary):
            os.unlink(_os_path(temporary))


def extract_selected_zip(archive_path: str | Path, destination: str | Path, selector: Selector) -> ExtractionStats:
    """Extract selected ZIP members with traversal checks and size-based resume."""
    archive_path = Path(archive_path)
    destination = Path(destination)
    destination_resolved = destination.resolve()
    selected: list[tuple[ZipInfo, Path]] = []
    selected_targets: dict[str, str] = {}
    with ZipFile(archive_path) as archive:
        for info in archive.infolist():
            mapped = selector(info.filename)
            if mapped is None or info.is_dir():
                continue
            if _is_zip_symlink(info):
                raise ArchiveLayoutError(f"archive symlink is not allowed: {info.filename!r}")
            relative = _safe_relative_path(mapped)
            target = (destination / relative).resolve()
            if not target.is_relative_to(destination_resolved):
                raise ArchiveLayoutError(f"unsafe archive member: {info.filename!r}")
            target_key = str(target).casefold()
            if target_key in selected_targets:
                raise ArchiveLayoutError(
                    f"archive members map to the same output: {selected_targets[target_key]!r} and {info.filename!r}"
                )
            selected_targets[target_key] = info.filename
            selected.append((info, target))

        extracted = skipped = bytes_written = 0
        for info, target in selected:
            if _path_exists(target):
                if not _path_is_file(target) or _path_size(target) != info.file_size:
                    raise FileExistsError(
                        f"existing output has size mismatch: {target} (expected {info.file_size} bytes)"
                    )
                skipped += 1
                continue
            with archive.open(info, "r") as source:
                _atomic_copy_stream(source, target, info.file_size)
            extracted += 1
            bytes_written += info.file_size
    return ExtractionStats(len(selected), extracted, skipped, bytes_written)


def _extract_selected_tar_stream(
    archive: tarfile.TarFile,
    destination: Path,
    selector: Selector,
    *,
    overwrite: bool,
) -> ExtractionStats:
    destination_resolved = destination.resolve()
    selected_targets: dict[str, str] = {}
    selected = extracted = skipped = bytes_written = 0
    for info in archive:
        mapped = selector(info.name)
        if mapped is None or info.isdir():
            continue
        selected += 1
        if info.issym() or info.islnk():
            raise ArchiveLayoutError(f"archive link is not allowed: {info.name!r}")
        if not info.isfile():
            raise ArchiveLayoutError(f"unsupported archive member: {info.name!r}")
        relative = _safe_relative_path(mapped)
        target = (destination / relative).resolve()
        if not target.is_relative_to(destination_resolved):
            raise ArchiveLayoutError(f"unsafe archive member: {info.name!r}")
        target_key = str(target).casefold()
        if target_key in selected_targets:
            raise ArchiveLayoutError(
                f"archive members map to the same output: {selected_targets[target_key]!r} and {info.name!r}"
            )
        selected_targets[target_key] = info.name

        if _path_exists(target) and not overwrite:
            if not _path_is_file(target) or _path_size(target) != info.size:
                raise FileExistsError(
                    f"existing output has size mismatch: {target} (expected {info.size} bytes)"
                )
            skipped += 1
            continue
        source = archive.extractfile(info)
        if source is None:
            raise ArchiveLayoutError(f"could not read archive member: {info.name!r}")
        with source:
            _atomic_copy_stream(source, target, info.size)
        extracted += 1
        bytes_written += info.size
    return ExtractionStats(selected, extracted, skipped, bytes_written)


def extract_selected_tar(
    archive_path: str | Path,
    destination: str | Path,
    selector: Selector,
    *,
    overwrite: bool = False,
) -> ExtractionStats:
    """Extract selected TAR members safely, with optional authoritative replacement."""
    with tarfile.open(Path(archive_path), mode="r|gz") as archive:
        return _extract_selected_tar_stream(
            archive,
            Path(destination),
            selector,
            overwrite=overwrite,
        )


def _copy_file_resumable(source: Path, destination: Path) -> bool:
    if _path_exists(destination):
        if not _path_is_file(destination) or _path_size(destination) != _path_size(source):
            raise FileExistsError(f"existing output has size mismatch: {destination}")
        return False
    os.makedirs(_os_path(destination.parent), exist_ok=True)
    with open(_os_path(source), "rb") as input_stream:
        _atomic_copy_stream(input_stream, destination, _path_size(source))
    return True


def _atomic_write_text(path: Path, content: str) -> Path:
    os.makedirs(_os_path(path.parent), exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        with open(_os_path(temporary), "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        os.replace(_os_path(temporary), _os_path(path))
    finally:
        if _path_exists(temporary):
            os.unlink(_os_path(temporary))
    return path


def write_json(path: str | Path, payload: object) -> Path:
    return _atomic_write_text(
        Path(path),
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
    )


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, object]]) -> Path:
    content = "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    return _atomic_write_text(Path(path), content)


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_ccd_entries(content: str) -> tuple[CcdEntry, ...]:
    entries: list[CcdEntry] = []
    seen: set[str] = set()
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"invalid CCD split row {line_number}: {line!r}")
        entry = CcdEntry(parts[0], int(parts[1]))
        key = entry.feature_path.casefold()
        if key in seen:
            raise ValueError(f"duplicate CCD split entry: {entry.feature_path}")
        seen.add(key)
        entries.append(entry)
    return tuple(entries)


def split_ccd_entries(
    official_train: Sequence[CcdEntry],
    official_test: Sequence[CcdEntry],
    *,
    seed: int,
    val_fraction: float,
) -> dict[str, tuple[CcdEntry, ...]]:
    """Derive validation only from official CCD train, stratified by video label."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between zero and one")
    train_names = {entry.feature_path.casefold() for entry in official_train}
    test_names = {entry.feature_path.casefold() for entry in official_test}
    overlap = sorted(train_names & test_names)
    if overlap:
        raise ValueError(f"CCD official train/test overlap: {overlap[:5]}")

    derived_train: list[CcdEntry] = []
    derived_val: list[CcdEntry] = []
    for label in (0, 1):
        group = [entry for entry in official_train if entry.label == label]
        generator = random.Random(seed + label)
        generator.shuffle(group)
        val_count = round(len(group) * val_fraction)
        derived_val.extend(group[:val_count])
        derived_train.extend(group[val_count:])

    return {
        "train": tuple(sorted(derived_train, key=lambda item: item.feature_path)),
        "val": tuple(sorted(derived_val, key=lambda item: item.feature_path)),
        "test": tuple(official_test),
    }


def _zip_file_names(archive_path: Path) -> tuple[str, ...]:
    with ZipFile(archive_path) as archive:
        return tuple(info.filename for info in archive.infolist() if not info.is_dir())


def _require_archive(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty archive: {path}")
    return path


def _bdd_image_selector(name: str) -> Path | None:
    prefix = "bdd100k/bdd100k/images/100k/"
    normalized = name.replace("\\", "/")
    if not normalized.startswith(prefix):
        return None
    relative = PurePosixPath(normalized[len(prefix) :])
    if len(relative.parts) < 2 or relative.parts[0] not in {"train", "val", "test"}:
        return None
    return Path("images") / "100k" / relative.parts[0] / relative.name


def _bdd_annotation_selector(name: str) -> Path | None:
    basename = PurePosixPath(name.replace("\\", "/")).name
    if basename in {"bdd100k_labels_images_train.json", "bdd100k_labels_images_val.json"}:
        return Path("annotations") / basename
    return None


def _validate_bdd_archive(archive: Path) -> dict[str, int]:
    counts = Counter()
    annotations: set[str] = set()
    for name in _zip_file_names(archive):
        mapped = _bdd_image_selector(name)
        if mapped is not None:
            counts[mapped.parts[2]] += 1
        annotation = _bdd_annotation_selector(name)
        if annotation is not None:
            annotations.add(annotation.name)
    expected = {"train": 70000, "val": 10000, "test": 20000}
    if dict(counts) != expected:
        raise ValueError(f"unexpected BDD100K 100k image counts: {dict(counts)}, expected {expected}")
    if annotations != {"bdd100k_labels_images_train.json", "bdd100k_labels_images_val.json"}:
        raise ValueError(f"missing BDD100K detection annotations: {sorted(annotations)}")
    return expected


def _manifest_image_count(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list):
        raise ValueError(f"invalid converter manifest: {path}")
    return len(images)


def _run_bdd_converter(dataset_root: Path, split: str, expected_count: int) -> Path:
    from adas_baselines.detection.bdd100k import convert_bdd100k_json

    output = dataset_root / "yolo" / split
    manifest = output / "manifest.json"
    report = output / "report.json"
    if output.exists() and any(output.iterdir()):
        if not manifest.is_file() or not report.is_file() or _manifest_image_count(manifest) != expected_count:
            raise FileExistsError(f"incomplete or incompatible BDD converter output: {output}")
        return manifest
    result = convert_bdd100k_json(
        dataset_root / "annotations" / f"bdd100k_labels_images_{split}.json",
        dataset_root / "images" / "100k" / split,
        output,
        image_size=(1280, 720),
    )
    if _manifest_image_count(result.manifest_path) != expected_count:
        raise ValueError(f"BDD converter did not produce {expected_count} {split} records")
    return result.manifest_path


def _sync_bdd_labels(dataset_root: Path, split: str, converter_manifest: Path) -> int:
    payload = json.loads(converter_manifest.read_text(encoding="utf-8"))
    copied = 0
    for entry in payload["images"]:
        source = converter_manifest.parent / Path(*PurePosixPath(entry["label"]).parts)
        target = dataset_root / "labels" / "100k" / split / Path(entry["image"]).with_suffix(".txt")
        copied += int(_copy_file_resumable(source, target))
    return copied


def _bdd_jsonl_records(dataset_root: Path, split: str, converter_manifest: Path | None) -> list[dict[str, object]]:
    converted_by_name: dict[str, Mapping[str, object]] = {}
    if converter_manifest is not None:
        payload = json.loads(converter_manifest.read_text(encoding="utf-8"))
        converted_by_name = {str(entry["image"]): entry for entry in payload["images"]}
    records: list[dict[str, object]] = []
    for path in sorted((dataset_root / "images" / "100k" / split).glob("*.jpg")):
        entry = converted_by_name.get(path.name)
        records.append(
            {
                "box_count": entry["box_count"] if entry is not None else None,
                "dataset": "BDD100K Detection",
                "image": path.relative_to(dataset_root).as_posix(),
                "label": (
                    f"labels/100k/{split}/{path.with_suffix('.txt').name}"
                    if entry is not None
                    else None
                ),
                "labeled": entry is not None,
                "split": split,
            }
        )
    return records


def _windows_forward_path(path: Path) -> str:
    return path.resolve().as_posix()


def _wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        raise ValueError(f"cannot derive WSL path from {resolved}")
    relative = resolved.relative_to(resolved.anchor).as_posix()
    return f"/mnt/{drive}/{relative}"


def _bdd_yaml(dataset_root: Path, *, wsl: bool) -> str:
    root_path = _wsl_path(dataset_root) if wsl else _windows_forward_path(dataset_root)
    platform = "wsl" if wsl else "windows"
    classes = (
        "pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
        "traffic light", "traffic sign",
    )
    names = "\n".join(f"  {index}: {json.dumps(name)}" for index, name in enumerate(classes))
    return (
        f"path: {json.dumps(root_path, ensure_ascii=False)}\n"
        f"train: manifests/train_images.{platform}.txt\n"
        f"val: manifests/val_images.{platform}.txt\n"
        f"test: manifests/test_images.{platform}.txt\n"
        "names:\n"
        f"{names}\n"
    )


def _write_bdd_image_lists(
    dataset_root: Path, converter_manifests: Mapping[str, Path]
) -> dict[str, dict[str, Path]]:
    outputs: dict[str, dict[str, Path]] = {}
    for split in ("train", "val", "test"):
        if split in converter_manifests:
            payload = json.loads(converter_manifests[split].read_text(encoding="utf-8"))
            names = [entry["image"] for entry in payload["images"]]
        else:
            names = [path.name for path in sorted((dataset_root / "images" / "100k" / split).glob("*.jpg"))]
        image_paths = [dataset_root / "images" / "100k" / split / name for name in names]
        windows_path = dataset_root / "manifests" / f"{split}_images.windows.txt"
        wsl_path = dataset_root / "manifests" / f"{split}_images.wsl.txt"
        _atomic_write_text(windows_path, "".join(f"{_windows_forward_path(path)}\n" for path in image_paths))
        _atomic_write_text(wsl_path, "".join(f"{_wsl_path(path)}\n" for path in image_paths))
        outputs[split] = {"windows": windows_path, "wsl": wsl_path}
    return outputs


def _copy_assignment_manifest(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def prepare_triet(data_root: Path, output_root: Path, *, dry_run: bool) -> dict[str, object]:
    archive = _require_archive(data_root / BDD_ARCHIVE)
    counts = _validate_bdd_archive(archive)
    dataset_root = output_root / "Triết" / "BDD100K"
    if dry_run:
        return {"track": "triet", "archive": str(archive), "planned_counts": counts}

    image_stats = extract_selected_zip(archive, dataset_root, _bdd_image_selector)
    annotation_stats = extract_selected_zip(archive, dataset_root, _bdd_annotation_selector)
    annotation_counts = {
        split: len(
            json.loads(
                (dataset_root / "annotations" / f"bdd100k_labels_images_{split}.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        for split in ("train", "val")
    }
    expected_annotation_counts = {"train": 69863, "val": 10000}
    if annotation_counts != expected_annotation_counts:
        raise ValueError(
            f"unexpected BDD100K annotation record counts: {annotation_counts}, "
            f"expected {expected_annotation_counts}"
        )
    converter_manifests: dict[str, Path] = {}
    for split in ("train", "val"):
        manifest = _run_bdd_converter(dataset_root, split, annotation_counts[split])
        _sync_bdd_labels(dataset_root, split, manifest)
        converter_manifests[split] = manifest

    from adas_baselines.detection.bdd100k import validate_disjoint_manifests

    validate_disjoint_manifests(converter_manifests)
    _write_bdd_image_lists(dataset_root, converter_manifests)
    manifest_paths: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        records = _bdd_jsonl_records(dataset_root, split, converter_manifests.get(split))
        if len(records) != counts[split]:
            raise ValueError(f"BDD100K {split} manifest count mismatch: {len(records)}")
        manifest_paths[split] = write_jsonl(dataset_root / "manifests" / f"{split}.jsonl", records)

    _atomic_write_text(dataset_root / "bdd100k_detection.windows.yaml", _bdd_yaml(dataset_root, wsl=False))
    _atomic_write_text(dataset_root / "bdd100k_detection.wsl.yaml", _bdd_yaml(dataset_root, wsl=True))
    summary = {
        "archive": {"name": archive.name, "size_bytes": archive.stat().st_size},
        "dataset": "BDD100K Detection",
        "image_extraction": asdict(image_stats),
        "annotation_extraction": asdict(annotation_stats),
        "splits": {
            split: {
                "count": counts[split],
                "labeled_count": annotation_counts.get(split, 0),
                "fully_labeled": annotation_counts.get(split, 0) == counts[split],
                "manifest": manifest_paths[split].relative_to(dataset_root).as_posix(),
                "manifest_sha256": sha256_file(manifest_paths[split]),
                "provenance": "official BDD100K split",
            }
            for split in ("train", "val", "test")
        },
    }
    write_json(dataset_root / "manifests" / "summary.json", summary)
    _atomic_write_text(dataset_root / "DATASET_README.md", _triet_dataset_readme(summary))

    assignment_manifest_root = ROOT / "Phân chia" / "Triết" / "manifests"
    _copy_assignment_manifest(converter_manifests["train"], assignment_manifest_root / "bdd100k_train.json")
    _copy_assignment_manifest(converter_manifests["val"], assignment_manifest_root / "bdd100k_val.json")
    _atomic_write_text(ROOT / "Phân chia" / "Triết" / "DATASET_PATHS.md", _triet_paths_readme(dataset_root))
    return summary


def _strip_prefix_selector(prefix: str) -> Selector:
    def select(name: str) -> Path | None:
        if not name.startswith(prefix):
            return None
        remainder = name[len(prefix) :]
        return Path(*PurePosixPath(remainder).parts) if remainder else None

    return select


def _identity_selector(name: str) -> Path | None:
    return Path(*PurePosixPath(name).parts) if name and not name.endswith("/") else None


def _extract_nested_zip(outer_archive: Path, member_name: str, destination: Path) -> ExtractionStats:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="adas-nested-", dir=destination.parent) as temp_dir:
        nested_path = Path(temp_dir) / PurePosixPath(member_name).name
        with ZipFile(outer_archive) as outer:
            try:
                info = outer.getinfo(member_name)
            except KeyError as error:
                raise FileNotFoundError(f"missing nested archive {member_name} in {outer_archive}") from error
            with outer.open(info, "r") as source:
                _atomic_copy_stream(source, nested_path, info.file_size)
        return extract_selected_zip(nested_path, destination, _identity_selector)


def _extract_nested_tar(
    outer_archive: Path,
    member_name: str,
    destination: Path,
    *,
    overwrite: bool = False,
) -> ExtractionStats:
    with ZipFile(outer_archive) as outer:
        try:
            info = outer.getinfo(member_name)
        except KeyError as error:
            raise FileNotFoundError(f"missing nested archive {member_name} in {outer_archive}") from error
        with outer.open(info, "r") as source, tarfile.open(fileobj=source, mode="r|gz") as archive:
            return _extract_selected_tar_stream(
                archive,
                destination,
                _identity_selector,
                overwrite=overwrite,
            )


def _find_single_archive(data_root: Path, pattern: str) -> Path:
    matches = sorted(path for path in data_root.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one archive matching {pattern!r} in {data_root}, found {len(matches)}"
        )
    return matches[0]


def _culane_manifest_records(
    dataset_root: Path,
    split: str,
    official_list: Path,
    *,
    scenarios: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    from adas_baselines.lane.culane import CULaneManifest

    manifest = CULaneManifest.from_official_list(official_list, dataset_root=dataset_root)
    records: list[dict[str, object]] = []
    for sample in manifest:
        image = sample.image_path
        annotation = image.with_suffix(".lines.txt")
        segmentation = sample.segmentation_path
        required = [image, annotation]
        if segmentation is not None:
            required.append(segmentation)
        missing = [path for path in required if not _path_is_file(path)]
        if missing:
            raise FileNotFoundError(f"CULane {split} sample is incomplete: {missing[0]}")
        image_relative = image.relative_to(dataset_root).as_posix()
        records.append(
            {
                "annotation": annotation.relative_to(dataset_root).as_posix(),
                "image": image_relative,
                "lane_presence": list(sample.lane_presence),
                "scenario": None if scenarios is None else scenarios.get(image_relative),
                "segmentation": (
                    None if segmentation is None else segmentation.relative_to(dataset_root).as_posix()
                ),
                "split": split,
            }
        )
    return records


def _culane_test_scenarios(dataset_root: Path) -> dict[str, str]:
    from adas_baselines.lane.culane import CULANE_OFFICIAL_TEST_SPLITS, CULaneManifest

    scenarios: dict[str, str] = {}
    for scenario, relative_list in CULANE_OFFICIAL_TEST_SPLITS.items():
        manifest = CULaneManifest.from_official_list(
            dataset_root / relative_list,
            dataset_root=dataset_root,
        )
        for sample in manifest:
            image = sample.image_path.relative_to(dataset_root).as_posix()
            if image in scenarios:
                raise ValueError(f"CULane test image appears in multiple scenarios: {image}")
            scenarios[image] = scenario
    return scenarios


def prepare_quan(data_root: Path, output_root: Path, *, dry_run: bool) -> dict[str, object]:
    driver_archives = {
        name: _find_single_archive(data_root, f"{name}*.tar.gz")
        for name in (
            "driver_23_30frame",
            "driver_100_30frame",
            "driver_161_90frame",
            "driver_182_30frame",
            "driver_193_90frame",
        )
    }
    package_003 = _find_single_archive(data_root, "CULane*-003.zip")
    package_007 = _find_single_archive(data_root, "CULane*-007.zip")
    culane_root = output_root / "Quân" / "CULane"
    sources = [*driver_archives.values(), package_003, package_007]
    if dry_run:
        return {
            "track": "quan",
            "dataset_root": str(culane_root),
            "archives": [str(path) for path in sources],
            "expected_splits": {"train": 88880, "val": 9675, "test": 34680},
        }

    extraction: dict[str, dict[str, int]] = {}

    def record_stats(name: str, stats: ExtractionStats) -> None:
        extraction[name] = asdict(stats)

    for name, archive in driver_archives.items():
        record_stats(name, extract_selected_tar(archive, culane_root, _identity_selector))
    record_stats(
        "driver_37_30frame",
        _extract_nested_tar(
            package_003,
            "CULane/driver_37_30frame.tar.gz",
            culane_root,
        ),
    )
    record_stats(
        "official_lists",
        _extract_nested_tar(package_003, "CULane/list.tar.gz", culane_root),
    )
    record_stats(
        "train_val_segmentation",
        _extract_nested_tar(package_007, "CULane/laneseg_label_w16.tar.gz", culane_root),
    )
    record_stats(
        "test_segmentation",
        _extract_nested_zip(
            package_007,
            "CULane/laneseg_label_w16_test.zip",
            culane_root,
        ),
    )
    # The CULane authors require this archive to replace pre-April-2018 train/val annotations.
    record_stats(
        "corrected_train_val_annotations",
        _extract_nested_tar(
            package_003,
            "CULane/annotations_new.tar.gz",
            culane_root,
            overwrite=True,
        ),
    )

    scenarios = _culane_test_scenarios(culane_root)
    records = {
        "train": _culane_manifest_records(
            culane_root,
            "train",
            culane_root / "list" / "train_gt.txt",
        ),
        "val": _culane_manifest_records(
            culane_root,
            "val",
            culane_root / "list" / "val_gt.txt",
        ),
        "test": _culane_manifest_records(
            culane_root,
            "test",
            culane_root / "list" / "test.txt",
            scenarios=scenarios,
        ),
    }
    expected_counts = {"train": 88880, "val": 9675, "test": 34680}
    actual_counts = {split: len(rows) for split, rows in records.items()}
    if actual_counts != expected_counts:
        raise ValueError(f"unexpected CULane split counts: {actual_counts}, expected {expected_counts}")
    image_sets = {split: {str(row["image"]) for row in rows} for split, rows in records.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = image_sets[left] & image_sets[right]
        if overlap:
            raise ValueError(f"CULane split leakage between {left} and {right}: {next(iter(overlap))}")
    if set(scenarios) != image_sets["test"]:
        raise ValueError("CULane scenario lists do not cover the official test split exactly")

    manifest_paths = {
        split: write_jsonl(culane_root / "manifests" / f"{split}.jsonl", rows)
        for split, rows in records.items()
    }
    summary = {
        "dataset": "CULane",
        "official_source": "https://xingangpan.github.io/projects/CULane.html",
        "archives": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in sources
        ],
        "extraction": extraction,
        "splits": {
            split: {
                "count": len(records[split]),
                "manifest": manifest_paths[split].relative_to(culane_root).as_posix(),
                "manifest_sha256": sha256_file(manifest_paths[split]),
                "provenance": "official CULane split",
            }
            for split in ("train", "val", "test")
        },
        "scenario_counts": dict(Counter(row["scenario"] for row in records["test"])),
        "split_overlap_count": 0,
        "status": "ready",
    }
    write_json(culane_root / "manifests" / "summary.json", summary)
    _atomic_write_text(culane_root / "DATASET_README.md", _quan_dataset_readme())

    assignment_root = ROOT / "Phân chia" / "Quân"
    assignment_manifest_root = assignment_root / "manifests"
    for split, source in manifest_paths.items():
        _copy_assignment_manifest(source, assignment_manifest_root / f"culane_{split}.jsonl")
    _copy_assignment_manifest(
        culane_root / "manifests" / "summary.json",
        assignment_manifest_root / "culane_summary.json",
    )
    _atomic_write_text(assignment_root / "DATASET_PATHS.md", _quan_paths_readme(culane_root))
    return summary


def _split_ids(ids: Sequence[str], *, seed: int, val_fraction: float) -> tuple[tuple[str, ...], tuple[str, ...]]:
    unique = sorted(set(ids))
    if len(unique) != len(ids):
        raise ValueError("duplicate sample IDs")
    generator = random.Random(seed)
    generator.shuffle(unique)
    val_count = round(len(unique) * val_fraction)
    validation = tuple(sorted(unique[:val_count]))
    training = tuple(sorted(unique[val_count:]))
    return training, validation


def _write_kitti_depth_manifests(khang_root: Path, selection_root: Path) -> dict[str, dict[str, object]]:
    from adas_baselines.depth.kitti import discover_kitti_selection

    manifests = khang_root / "KITTI" / "manifests"
    val_root = selection_root / "val_selection_cropped"
    validation = discover_kitti_selection(val_root)
    val_records = [
        {
            "dataset": "KITTI Depth Prediction",
            "ground_truth": f"KITTI/depth_selection/val_selection_cropped/{sample.ground_truth_path}",
            "image": f"KITTI/depth_selection/val_selection_cropped/{sample.image_path}",
            "labeled": True,
            "sample_id": sample.sample_id,
            "split": "val",
        }
        for sample in validation
    ]
    prediction_root = selection_root / "test_depth_prediction_anonymous"
    test_records = [
        {
            "dataset": "KITTI Depth Prediction",
            "ground_truth": None,
            "image": path.relative_to(khang_root).as_posix(),
            "intrinsics": (prediction_root / "intrinsics" / f"{path.stem}.txt").relative_to(khang_root).as_posix(),
            "labeled": False,
            "sample_id": path.stem,
            "split": "test",
        }
        for path in sorted((prediction_root / "image").glob("*.png"))
    ]
    paths = {
        "train": write_jsonl(manifests / "depth_train.jsonl", ()),
        "val": write_jsonl(manifests / "depth_val.jsonl", val_records),
        "test": write_jsonl(manifests / "depth_test.jsonl", test_records),
    }
    return {
        "train": {
            "available": False,
            "count": 0,
            "labeled": False,
            "manifest": paths["train"].relative_to(khang_root).as_posix(),
            "reason": "The downloaded KITTI depth selection package contains validation/test data, not training depth data.",
        },
        "val": {
            "available": True,
            "count": len(val_records),
            "labeled": True,
            "manifest": paths["val"].relative_to(khang_root).as_posix(),
        },
        "test": {
            "available": True,
            "count": len(test_records),
            "labeled": False,
            "manifest": paths["test"].relative_to(khang_root).as_posix(),
        },
    }


def _write_kitti_object_manifests(khang_root: Path, object_root: Path, *, seed: int) -> dict[str, dict[str, object]]:
    training_images = {path.stem: path for path in (object_root / "training" / "image_2").glob("*.png")}
    labels = {path.stem: path for path in (object_root / "training" / "label_2").glob("*.txt")}
    training_calib = {path.stem: path for path in (object_root / "training" / "calib").glob("*.txt")}
    ids = sorted(set(training_images) & set(labels) & set(training_calib))
    if len(ids) != 7481 or set(training_images) != set(ids) or set(labels) != set(ids) or set(training_calib) != set(ids):
        raise ValueError(
            "KITTI object training image/label/calibration mismatch; expected 7481 complete samples"
        )
    train_ids, val_ids = _split_ids(ids, seed=seed, val_fraction=0.2)
    test_images = sorted((object_root / "testing" / "image_2").glob("*.png"))
    test_calib = {path.stem: path for path in (object_root / "testing" / "calib").glob("*.txt")}
    if len(test_images) != 7518 or {path.stem for path in test_images} != set(test_calib):
        raise ValueError("KITTI object test image/calibration mismatch; expected 7518 samples")

    manifest_root = khang_root / "KITTI" / "manifests"

    def labeled_record(sample_id: str, split: str) -> dict[str, object]:
        return {
            "calibration": training_calib[sample_id].relative_to(khang_root).as_posix(),
            "dataset": "KITTI Object Detection auxiliary split",
            "image": training_images[sample_id].relative_to(khang_root).as_posix(),
            "label": labels[sample_id].relative_to(khang_root).as_posix(),
            "labeled": True,
            "official_source_split": "training",
            "sample_id": sample_id,
            "split": split,
        }

    records = {
        "train": [labeled_record(sample_id, "train") for sample_id in train_ids],
        "val": [labeled_record(sample_id, "val") for sample_id in val_ids],
        "test": [
            {
                "calibration": test_calib[path.stem].relative_to(khang_root).as_posix(),
                "dataset": "KITTI Object Detection auxiliary split",
                "image": path.relative_to(khang_root).as_posix(),
                "label": None,
                "labeled": False,
                "official_source_split": "testing",
                "sample_id": path.stem,
                "split": "test",
            }
            for path in test_images
        ],
    }
    result: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test"):
        path = write_jsonl(manifest_root / f"object_{split}.jsonl", records[split])
        result[split] = {
            "count": len(records[split]),
            "labeled": split != "test",
            "manifest": path.relative_to(khang_root).as_posix(),
            "provenance": (
                f"deterministic 80/20 project split of official training IDs, seed={seed}"
                if split != "test"
                else "official unlabeled KITTI test split"
            ),
        }
    return result


def _parse_crash_annotations(content: str) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    pattern = re.compile(r"^(\d{6}),(\[.*\]),([^,]*),([^,]*),([^,]*),([^,]*),([^,]*)$")
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        match = pattern.match(line.strip())
        if match is None:
            raise ValueError(f"invalid Crash-1500 annotation row {line_number}")
        video_id, labels_raw, start_frame, youtube_id, timing, weather, ego_involve = match.groups()
        frame_labels = ast.literal_eval(labels_raw)
        if not isinstance(frame_labels, list) or len(frame_labels) != 50 or any(value not in {0, 1} for value in frame_labels):
            raise ValueError(f"invalid frame labels for crash video {video_id}")
        records[video_id] = {
            "ego_involved": ego_involve,
            "frame_labels": frame_labels,
            "start_frame": start_frame,
            "timing": timing,
            "weather": weather,
            "youtube_id": youtube_id,
        }
    if len(records) != 1500:
        raise ValueError(f"expected 1500 Crash-1500 annotations, got {len(records)}")
    return records


def _write_ccd_manifests(khang_root: Path, ccd_root: Path, *, seed: int) -> dict[str, dict[str, object]]:
    source_train = _read_ccd_entries((ccd_root / "source_splits" / "train.txt").read_text(encoding="utf-8"))
    source_test = _read_ccd_entries((ccd_root / "source_splits" / "test.txt").read_text(encoding="utf-8"))
    if len(source_train) != 3600 or Counter(entry.label for entry in source_train) != Counter({0: 2400, 1: 1200}):
        raise ValueError("unexpected official CCD train split")
    if len(source_test) != 900 or Counter(entry.label for entry in source_test) != Counter({0: 600, 1: 300}):
        raise ValueError("unexpected official CCD test split")
    split_entries = split_ccd_entries(source_train, source_test, seed=seed, val_fraction=0.2)
    annotations = _parse_crash_annotations((ccd_root / "annotations" / "Crash-1500.txt").read_text(encoding="utf-8"))

    result: dict[str, dict[str, object]] = {}
    all_video_paths: set[str] = set()
    for split in ("train", "val", "test"):
        records: list[dict[str, object]] = []
        for entry in split_entries[split]:
            video = ccd_root / Path(*PurePosixPath(entry.video_path).parts)
            if not video.is_file():
                raise FileNotFoundError(f"CCD split references missing video: {video}")
            if entry.video_path in all_video_paths:
                raise ValueError(f"CCD video leakage across derived splits: {entry.video_path}")
            all_video_paths.add(entry.video_path)
            record: dict[str, object] = {
                "class_name": "crash" if entry.label else "normal",
                "dataset": "Car Crash Dataset (CCD)",
                "label": entry.label,
                "labeled": True,
                "official_source_split": "test" if split == "test" else "train",
                "split": split,
                "video": f"CarCrash/{entry.video_path}",
                "video_id": PurePosixPath(entry.feature_path).stem,
            }
            if entry.label:
                record["accident_annotation"] = annotations[record["video_id"]]
            records.append(record)
        path = write_jsonl(ccd_root / "manifests" / f"{split}.jsonl", records)
        counts = Counter(record["class_name"] for record in records)
        result[split] = {
            "class_counts": dict(sorted(counts.items())),
            "count": len(records),
            "manifest": path.relative_to(khang_root).as_posix(),
            "provenance": (
                f"stratified 80/20 split derived only from official train, seed={seed}"
                if split != "test"
                else "official CCD test split preserved unchanged"
            ),
        }
    return result


def prepare_khang(data_root: Path, output_root: Path, *, dry_run: bool, seed: int) -> dict[str, object]:
    kitti_root = data_root / "KITTI"
    depth_archive = _require_archive(kitti_root / "data_depth_selection.zip")
    devkit_archive = _require_archive(kitti_root / "devkit_depth.zip")
    object_images_archive = _require_archive(data_root / "data_object_image_2.zip")
    labels_archive = _require_archive(kitti_root / "data_object_label_2.zip")
    calib_archive = _require_archive(kitti_root / "data_object_calib.zip")
    ccd_archive = _require_archive(data_root / CCD_ARCHIVE)
    normal_archive = _require_archive(data_root / "Normal-001.zip")
    khang_root = output_root / "Khang"
    if dry_run:
        return {
            "track": "khang",
            "archives": [
                str(path) for path in (
                    depth_archive, devkit_archive, object_images_archive, labels_archive,
                    calib_archive, ccd_archive, normal_archive,
                )
            ],
            "seed": seed,
        }

    extraction: dict[str, dict[str, int]] = {}

    def record_stats(name: str, stats: ExtractionStats) -> None:
        extraction[name] = asdict(stats)

    selection_root = khang_root / "KITTI" / "depth_selection"
    record_stats("kitti_depth_selection", extract_selected_zip(depth_archive, selection_root, _strip_prefix_selector("depth_selection/")))
    record_stats("kitti_depth_devkit", extract_selected_zip(devkit_archive, khang_root / "KITTI" / "depth_devkit", _identity_selector))
    object_root = khang_root / "KITTI" / "object"
    record_stats("kitti_object_images", extract_selected_zip(object_images_archive, object_root, _identity_selector))
    record_stats("kitti_object_labels", extract_selected_zip(labels_archive, object_root, _identity_selector))
    record_stats("kitti_object_calibration", extract_selected_zip(calib_archive, object_root, _identity_selector))

    ccd_root = khang_root / "CarCrash"
    metadata_mapping = {
        "CarCrash/videos/Crash-1500.txt": Path("annotations") / "Crash-1500.txt",
        "CarCrash/vgg16_features/train.txt": Path("source_splits") / "train.txt",
        "CarCrash/vgg16_features/test.txt": Path("source_splits") / "test.txt",
        "CarCrash/README.md": Path("SOURCE_README.md"),
    }
    record_stats("ccd_metadata", extract_selected_zip(ccd_archive, ccd_root, lambda name: metadata_mapping.get(name)))
    record_stats(
        "ccd_crash_videos",
        _extract_nested_zip(ccd_archive, "CarCrash/videos/Crash-1500.zip", ccd_root / "videos" / "crash"),
    )
    record_stats("ccd_normal_videos", extract_selected_zip(normal_archive, ccd_root / "videos" / "normal", _identity_selector))

    depth_splits = _write_kitti_depth_manifests(khang_root, selection_root)
    object_splits = _write_kitti_object_manifests(khang_root, object_root, seed=seed)
    ccd_splits = _write_ccd_manifests(khang_root, ccd_root, seed=seed)
    summary = {
        "datasets": {
            "car_crash_dataset": {"splits": ccd_splits, "use": "TTC/risk stress-test and accident anticipation analysis"},
            "kitti_depth": {"splits": depth_splits, "use": "primary metric-depth evaluation"},
            "kitti_object": {"splits": object_splits, "use": "auxiliary calibration/object-distance experiments"},
        },
        "extraction": extraction,
        "seed": seed,
    }
    write_json(khang_root / "manifests" / "summary.json", summary)
    _atomic_write_text(khang_root / "DATASET_README.md", _khang_dataset_readme(summary))
    _atomic_write_text(khang_root / "KITTI" / "DATASET_README.md", _kitti_readme(summary))
    _atomic_write_text(ccd_root / "DATASET_README.md", _ccd_readme(summary))
    _atomic_write_text(ROOT / "Phân chia" / "Khang" / "DATASET_PATHS.md", _khang_paths_readme(khang_root))
    return summary


def _triet_dataset_readme(summary: Mapping[str, object]) -> str:
    return """# Dataset của Triết — BDD100K Detection

## Bắt đầu nhanh

- WSL2 dataset config: `bdd100k_detection.wsl.yaml`.
- Windows dataset config: `bdd100k_detection.windows.yaml`.
- Train/val dùng official BDD100K labels; official test không có public detection labels và chỉ dùng inference/demo.
- Archive có 70,000 train images nhưng official detection JSON có 69,863 records. Training list chỉ dùng 69,863 ảnh có annotation record; 137 ảnh còn lại vẫn được giữ và đánh dấu `labeled=false` trong JSONL, không bị coi nhầm là background.
- Không tự đổi class order. Xem converter manifests tại `yolo/train/manifest.json` và `yolo/val/manifest.json`.

## Cấu trúc

```text
BDD100K/
├── images/100k/{train,val,test}/
├── labels/100k/{train,val}/
├── annotations/
├── yolo/{train,val}/
├── manifests/{train,val,test}.jsonl
└── bdd100k_detection.{windows,wsl}.yaml
```

## Split và tính hợp lệ

| Split | Số ảnh | Annotation records | Mục đích |
|---|---:|---:|---|
| train | 70,000 | 69,863 | training chỉ trên image list có annotation |
| val | 10,000 | 10,000 | model selection và benchmark |
| test | 20,000 | 0 | blind inference/demo; không tự báo mAP |

Nguồn là official BDD100K split. Không random-resplit và không dùng test để tune. Raw `Data/archive.zip` được giữ nguyên.

Paper: Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020, https://doi.org/10.1109/CVPR42600.2020.00263
"""


def _triet_paths_readme(dataset_root: Path) -> str:
    return _member_paths_readme("Triết")


def _khang_dataset_readme(summary: Mapping[str, object]) -> str:
    return """# Dataset của Khang — KITTI Depth, KITTI Object và CCD

## Dùng dataset nào cho việc gì?

1. `KITTI/depth_selection`: benchmark chính cho metric depth. Gói đã tải chỉ có labeled validation và unlabeled test; không có training depth data.
2. `KITTI/object`: auxiliary data cho calibration/object-distance experiments. Project tạo train/val deterministic từ official labeled training IDs; official test vẫn unlabeled.
3. `CarCrash`: video-level TTC/risk stress-test. Đây không phải ground-truth metric-depth dataset.

Không dùng CCD test để tune. Không tách frame của cùng video sang nhiều split. Không trộn CARLA oracle ground truth vào predicted mode.

Đọc tiếp `KITTI/DATASET_README.md`, `CarCrash/DATASET_README.md` và `manifests/summary.json`.
"""


def _kitti_readme(summary: Mapping[str, object]) -> str:
    return """# KITTI data protocol

## Depth Prediction

- `manifests/depth_train.jsonl` rỗng có chủ ý: archive hiện có không chứa training depth data.
- `manifests/depth_val.jsonl`: 1,000 RGB/ground-truth pairs từ `val_selection_cropped`; dùng để báo AbsRel, SqRel, RMSE, RMSE-log và delta metrics.
- `manifests/depth_test.jsonl`: 500 RGB images từ anonymous depth-prediction test; không có public ground truth.
- Devkit nằm tại `depth_devkit/devkit/`.

## Object auxiliary split

- Official KITTI `training` có 7,481 labeled samples; project tách deterministic 80/20 với seed 42 thành train 5,985 và val 1,496.
- Official KITTI `testing` có 7,518 unlabeled samples và được giữ làm test.
- Đây là project split phục vụ auxiliary experiments, không được gọi là official KITTI train/val split trong báo cáo.

Benchmark chính của Track C vẫn là official KITTI Depth validation. Không suy diễn metric từ unlabeled test.
"""


def _ccd_readme(summary: Mapping[str, object]) -> str:
    return """# Car Crash Dataset (CCD) protocol

CCD chứa 1,500 crash videos và 3,000 normal videos. Normal videos được dataset authors lấy mẫu từ BDD100K; vì vậy CCD chỉ dùng downstream accident/TTC stress-test, không gộp vào BDD100K detector benchmark.

## Derived train/val/test

Official metadata cung cấp train 3,600 (2,400 normal + 1,200 crash) và test 900 (600 normal + 300 crash). Project giữ nguyên official test, sau đó stratified-split official train theo video với seed 42:

| Split | Normal | Crash | Tổng |
|---|---:|---:|---:|
| train | 1,920 | 960 | 2,880 |
| val | 480 | 240 | 720 |
| test | 600 | 300 | 900 |

Một video chỉ thuộc đúng một split. Frame labels và environmental attributes của crash videos được nhúng trong JSONL manifests. Các VGG16 feature archives không được extract vì pipeline hiện tại dùng raw video và perception models riêng.

Paper: Bao, Yu, Kong, *Uncertainty-based Traffic Accident Anticipation with Spatio-Temporal Relational Learning*, ACM MM 2020.
"""


def _khang_paths_readme(dataset_root: Path) -> str:
    return _member_paths_readme("Khang")


def _quan_dataset_readme() -> str:
    return """# Dataset của Quân — CULane

## Trạng thái

- Train: 88,880 ảnh theo official split.
- Validation: 9,675 ảnh theo official split.
- Test: 34,680 ảnh, chia thành chín official scenarios.
- `annotations_new.tar.gz` đã được áp dụng sau các driver archives để dùng corrected train/val raw annotations.
- `laneseg_label_w16` dùng cho train/val segmentation supervision.
- Không random-resplit; manifests giữ nguyên thứ tự official list.

## Cấu trúc

```text
CULane/
├── driver_23_30frame/
├── driver_37_30frame/
├── driver_100_30frame/
├── driver_161_90frame/
├── driver_182_30frame/
├── driver_193_90frame/
├── laneseg_label_w16/
├── laneseg_label_w16_test/
├── list/
└── manifests/{train,val,test,summary}.*
```

## Quy tắc sử dụng

- Train chỉ dùng `train`; chọn checkpoint/hyperparameter trên `val`; khóa cấu hình trước khi chạy `test`.
- Official scenario names và evaluator protocol không được tự sửa.
- Không đưa ảnh/annotation CULane lên public repository hoặc public Drive. Dataset license cấm phân phối dataset hoặc modified dataset; chỉ chia sẻ quyền truy cập nội bộ theo quy định của nhóm/trường.
- Raw archives tại `Data/` được giữ nguyên.

Nguồn và license: https://xingangpan.github.io/projects/CULane.html
Paper: Pan et al., *Spatial As Deep: Spatial CNN for Traffic Scene Understanding*, AAAI 2018.
"""


def _quan_paths_readme(dataset_root: Path) -> str:
    return _member_paths_readme("Quân")


def _member_paths_readme(member: str) -> str:
    assignments = {
        "Triết": (
            "`canonical/BDD100K`, `canonical/KITTI/Tracking`, `canonical/Integration`",
            "BDD100K và KITTI Tracking",
        ),
        "Quân": ("`canonical/CULane`, `canonical/Integration`", "CULane"),
        "Khang": (
            "`canonical/KITTI/Depth`, `canonical/KITTI/Object`, `canonical/KITTI/Tracking`, `canonical/CCD`, `canonical/Integration`",
            "KITTI Depth/Object/Tracking và CCD",
        ),
    }
    paths, datasets = assignments[member]
    kaggle = "\n- Kaggle: `export ADAS_DATA_ROOT='/kaggle/input/<private-dataset-name>'`." if member == "Triết" else ""
    depth_warning = (
        "\n\nKITTI Depth hiện chỉ `evaluation-only`: 0 train, 1.000 labeled val, 500 unlabeled test. Không báo fine-tuning."
        if member == "Khang"
        else ""
    )
    return f"""# Dataset paths - {member}

Data root chuẩn: `E:\\Đồ án\\data`. Folder bundle không chứa image/video payload.

- Windows PowerShell: `$env:ADAS_DATA_ROOT = 'E:\\Đồ án\\data'`.
- WSL2: `export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'`.{kaggle}
- Dataset được giao: {paths}.
- Manifest copy dành cho thành viên: `E:\\Đồ án\\data\\members\\{member}\\manifests`.

Đọc `E:\\Đồ án\\data\\README.md` và README dataset trước khi chạy {datasets}. Không resplit, sửa annotation, đổi class order hoặc dùng test để tune.{depth_warning}
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("triet", "quan", "khang", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    results: dict[str, object] = {}
    if args.track in {"triet", "all"}:
        print("[Triet] validating and preparing BDD100K...", flush=True)
        results["triet"] = prepare_triet(args.data_root, args.output_root, dry_run=args.dry_run)
    if args.track in {"quan", "all"}:
        print("[Quan] validating and preparing CULane...", flush=True)
        results["quan"] = prepare_quan(args.data_root, args.output_root, dry_run=args.dry_run)
    if args.track in {"khang", "all"}:
        print("[Khang] validating and preparing KITTI/CCD...", flush=True)
        results["khang"] = prepare_khang(
            args.data_root, args.output_root, dry_run=args.dry_run, seed=args.seed
        )
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
