#!/usr/bin/env python3
"""Safely prepare the nuScenes subset used by Fly-Looming research."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
from typing import Any, Iterable, Sequence
import zipfile


CAMERA_ARCHIVE_PREFIX = "v1.0-trainval"
METADATA_ARCHIVE = "v1.0-trainval_meta.tgz"
CAN_BUS_ARCHIVE = "can_bus.zip"
MAP_ARCHIVE = "nuScenes-map-expansion-v1.3.zip"


def is_front_camera_member(name: str) -> bool:
    normalized = name.replace("\\", "/").lstrip("./")
    return normalized.startswith("samples/CAM_FRONT/") or normalized.startswith(
        "sweeps/CAM_FRONT/"
    )


def safe_destination(root: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"unsafe archive member: {member_name}")
    destination = root.joinpath(*pure.parts)
    resolved_root = root.resolve()
    resolved_destination = destination.resolve()
    try:
        resolved_destination.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"unsafe archive member: {member_name}") from exc
    return destination


def prepare_dataset(
    root: Path,
    *,
    camera_parts: Sequence[int],
    manifest_path: Path,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    archives = [root / METADATA_ARCHIVE]
    archives.extend(
        root / f"{CAMERA_ARCHIVE_PREFIX}{part:02d}_blobs_camera.tgz"
        for part in camera_parts
    )
    archives.extend((root / CAN_BUS_ARCHIVE, root / MAP_ARCHIVE))
    for archive in archives:
        if not archive.is_file() or archive.stat().st_size <= 0:
            raise FileNotFoundError(f"required archive is missing or empty: {archive}")

    started = time.time()
    archive_records = [
        {
            "path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": _sha256(archive),
        }
        for archive in archives
    ]
    extraction_records: list[dict[str, Any]] = []
    extraction_records.append(
        _extract_tar(root / METADATA_ARCHIVE, root, predicate=lambda _: True)
    )
    for part in camera_parts:
        archive = root / f"{CAMERA_ARCHIVE_PREFIX}{part:02d}_blobs_camera.tgz"
        extraction_records.append(
            _extract_tar(archive, root, predicate=is_front_camera_member)
        )
    extraction_records.append(_extract_zip(root / CAN_BUS_ARCHIVE, root))
    extraction_records.append(_extract_zip(root / MAP_ARCHIVE, root / "maps"))

    manifest = {
        "schema": "fly_looming_nuscenes_preparation",
        "schema_version": 1,
        "root": str(root),
        "camera_parts": list(camera_parts),
        "archives": archive_records,
        "extractions": extraction_records,
        "dataset_checks": _dataset_checks(root),
        "elapsed_seconds": time.time() - started,
    }
    manifest["status"] = (
        "ready" if all(manifest["dataset_checks"].values()) else "incomplete"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _extract_tar(
    archive: Path,
    root: Path,
    *,
    predicate: Any,
) -> dict[str, Any]:
    extracted_files = 0
    extracted_bytes = 0
    skipped_existing = 0
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            if not member.isfile() or not predicate(member.name):
                continue
            destination = safe_destination(root, member.name)
            if destination.is_file() and destination.stat().st_size == member.size:
                skipped_existing += 1
                continue
            source = handle.extractfile(member)
            if source is None:
                raise ValueError(f"failed to read archive member: {member.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".extracting")
            with source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if temporary.stat().st_size != member.size:
                temporary.unlink(missing_ok=True)
                raise ValueError(f"extracted size mismatch: {member.name}")
            os.replace(temporary, destination)
            extracted_files += 1
            extracted_bytes += member.size
    return {
        "archive": str(archive),
        "mode": "tar",
        "extracted_files": extracted_files,
        "extracted_bytes": extracted_bytes,
        "skipped_existing": skipped_existing,
    }


def _extract_zip(archive: Path, root: Path) -> dict[str, Any]:
    extracted_files = 0
    extracted_bytes = 0
    skipped_existing = 0
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            if member.is_dir():
                continue
            destination = safe_destination(root, member.filename)
            if destination.is_file() and destination.stat().st_size == member.file_size:
                skipped_existing += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".extracting")
            with handle.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if temporary.stat().st_size != member.file_size:
                temporary.unlink(missing_ok=True)
                raise ValueError(f"extracted size mismatch: {member.filename}")
            os.replace(temporary, destination)
            extracted_files += 1
            extracted_bytes += member.file_size
    return {
        "archive": str(archive),
        "mode": "zip",
        "extracted_files": extracted_files,
        "extracted_bytes": extracted_bytes,
        "skipped_existing": skipped_existing,
    }


def _dataset_checks(root: Path) -> dict[str, bool]:
    metadata = root / "v1.0-trainval"
    return {
        "metadata": all(
            (metadata / name).is_file()
            for name in (
                "scene.json",
                "sample.json",
                "sample_data.json",
                "sample_annotation.json",
                "ego_pose.json",
                "calibrated_sensor.json",
            )
        ),
        "cam_front_samples": any((root / "samples" / "CAM_FRONT").glob("*.jpg")),
        "cam_front_sweeps": any((root / "sweeps" / "CAM_FRONT").glob("*.jpg")),
        "can_bus": (root / "can_bus").is_dir(),
        "map_expansion": (root / "maps" / "expansion").is_dir(),
    }


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--camera-parts", type=int, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = prepare_dataset(
        args.root,
        camera_parts=tuple(args.camera_parts),
        manifest_path=args.manifest,
    )
    print(json.dumps({"status": manifest["status"], "manifest": str(args.manifest)}))
    return 0 if manifest["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
