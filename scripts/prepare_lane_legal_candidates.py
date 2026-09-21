"""Select real Vietnamese road frames for human Lane Legal annotation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import sys
from typing import Iterator, Mapping, Sequence
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


class _Source:
    def names(self) -> list[str]:
        raise NotImplementedError

    def read(self, name: str) -> bytes:
        raise NotImplementedError


class _DirectorySource(_Source):
    def __init__(self, root: Path) -> None:
        self.root = root

    def names(self) -> list[str]:
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def read(self, name: str) -> bytes:
        return (self.root / PurePosixPath(name)).read_bytes()


class _ZipSource(_Source):
    def __init__(self, path: Path) -> None:
        self.archive = ZipFile(path)

    def names(self) -> list[str]:
        return sorted(
            info.filename
            for info in self.archive.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in IMAGE_SUFFIXES
        )

    def read(self, name: str) -> bytes:
        return self.archive.read(name)

    def close(self) -> None:
        self.archive.close()


@contextmanager
def _open_source(path: Path) -> Iterator[_Source]:
    if path.is_dir():
        yield _DirectorySource(path)
        return
    if path.is_file() and path.suffix.lower() == ".zip":
        source = _ZipSource(path)
        try:
            yield source
        finally:
            source.close()
        return
    raise ValueError(f"source must be a directory or ZIP: {path}")


def _group(name: str, group_size: int) -> str:
    path = PurePosixPath(name)
    try:
        block = int(path.stem) // group_size
        return f"{path.parent.as_posix()}:block-{block:04d}"
    except ValueError:
        return f"{path.parent.as_posix()}:{path.stem.split('_')[0]}"


def _quality(raw: bytes) -> tuple[float, int, int]:
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable image")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lower = gray[int(height * 0.42) :, :]
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(lower, 60, 160)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, width // 40),
        minLineLength=max(20, width // 12),
        maxLineGap=max(8, width // 60),
    )
    lane_lines = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            slope = abs((y2 - y1) / (x2 - x1 + 1e-6))
            if length >= width * 0.08 and 0.15 <= slope <= 8:
                lane_lines += 1
    exposure = 1.0 - abs(float(gray.mean()) - 128.0) / 128.0
    score = lane_lines * 12.0 + min(blur, 1000.0) * 0.02 + max(0.0, exposure) * 10.0
    return score, width, height


def prepare_lane_legal_candidates(
    source_path: Path,
    output_root: Path,
    *,
    counts: Mapping[str, int],
    seed: int,
    group_size: int = 100,
    max_per_group: int = 20,
) -> dict[str, object]:
    if group_size <= 0 or max_per_group <= 0:
        raise ValueError("group_size and max_per_group must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    requested = {split: int(counts.get(split, 0)) for split in SPLITS}
    if any(value < 0 for value in requested.values()) or not sum(requested.values()):
        raise ValueError("split counts must be non-negative and not all zero")

    rng = random.Random(seed)
    with _open_source(source_path) as source:
        unique: dict[str, dict[str, object]] = {}
        seen_hashes: set[str] = set()
        unreadable = 0
        for name in source.names():
            raw = source.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            try:
                score, width, height = _quality(raw)
            except ValueError:
                unreadable += 1
                continue
            unique[name] = {
                "raw": raw,
                "sha256": digest,
                "score": score,
                "width": width,
                "height": height,
                "group": _group(name, group_size),
            }

        grouped: defaultdict[str, list[tuple[str, dict[str, object]]]] = defaultdict(list)
        for name, item in unique.items():
            grouped[str(item["group"])].append((name, item))
        for rows in grouped.values():
            rows.sort(key=lambda entry: (-float(entry[1]["score"]), entry[0]))
        group_names = sorted(grouped)
        rng.shuffle(group_names)

        selected: list[tuple[str, str, dict[str, object]]] = []
        assigned_groups: set[str] = set()
        for split in SPLITS:
            remaining = requested[split]
            for group_name in group_names:
                if remaining <= 0:
                    break
                if group_name in assigned_groups:
                    continue
                take = min(remaining, max_per_group, len(grouped[group_name]))
                if take <= 0:
                    continue
                selected.extend((split, name, item) for name, item in grouped[group_name][:take])
                assigned_groups.add(group_name)
                remaining -= take
            if remaining:
                raise ValueError(f"not enough group-disjoint candidates for {split}: missing {remaining}")

        rows: list[dict[str, object]] = []
        split_index = {split: 0 for split in SPLITS}
        for split, source_member, item in selected:
            index = split_index[split]
            split_index[split] += 1
            suffix = Path(source_member).suffix.lower() or ".jpg"
            relative = Path("images") / split / f"lane-legal-{split}-{index:04d}{suffix}"
            destination = output_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(item["raw"])
            rows.append(
                {
                    "image_id": destination.stem,
                    "image_path": relative.as_posix(),
                    "image_sha256": item["sha256"],
                    "width": item["width"],
                    "height": item["height"],
                    "split": split,
                    "source_member": source_member,
                    "provenance": {
                        "source_type": "real",
                        "source_id": source_member,
                        "location_group": item["group"],
                        "license_or_consent": "approved",
                    },
                    "selection": {"lane_visibility_score": round(float(item["score"]), 6)},
                    "annotation_status": "pending",
                    "lane_annotations": [],
                }
            )

    order = {split: index for index, split in enumerate(SPLITS)}
    rows.sort(key=lambda row: (order[str(row["split"])], str(row["source_member"])))
    manifest = output_root / "candidate_manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    selected_by_split = {split: sum(row["split"] == split for row in rows) for split in SPLITS}
    report = {
        "source": str(source_path.resolve()),
        "seed": seed,
        "group_size": group_size,
        "max_per_group": max_per_group,
        "unique_readable_images": len(unique),
        "unreadable_images": unreadable,
        "selected_by_split": selected_by_split,
        "selected_groups": len(assigned_groups),
        "manifest": str(manifest.resolve()),
    }
    (output_root / "selection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--group-size", type=int, default=100)
    parser.add_argument("--max-per-group", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = prepare_lane_legal_candidates(
        args.source,
        args.output_root,
        counts={"train": args.train, "val": args.val, "test": args.test},
        seed=args.seed,
        group_size=args.group_size,
        max_per_group=args.max_per_group,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
