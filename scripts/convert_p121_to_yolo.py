"""Convert the validated P.121 training manifest into a YOLO train-only package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"manifest line {line_number} must be an object")
        rows.append(value)
    return rows


def convert_p121_manifest_to_yolo(
    manifest_path: Path,
    data_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Create deterministic YOLO images/labels without inventing a validation split."""

    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    root = data_root.resolve()
    rows = sorted(_load_rows(manifest_path), key=lambda row: str(row.get("image_id", "")))
    image_count = 0
    instance_count = 0
    transfer_modes: dict[str, int] = {"hardlink": 0, "copy": 0}
    converted: list[dict[str, Any]] = []

    for row in rows:
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError("every record requires image_id")
        if row.get("split") != "train":
            raise ValueError(f"P.121 YOLO package accepts train records only: {image_id}")
        relative = Path(str(row.get("image_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe image_path for {image_id}")
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"image_path escapes data_root for {image_id}") from exc
        if not source.is_file():
            raise FileNotFoundError(source)

        width = row.get("width")
        height = row.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError(f"invalid dimensions for {image_id}")
        labels: list[str] = []
        for instance in row.get("instances", []):
            if instance.get("sign_type") != "P.121":
                raise ValueError(f"unexpected sign_type for {image_id}")
            bbox = instance.get("bbox_xyxy")
            if not (
                isinstance(bbox, list)
                and len(bbox) == 4
                and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in bbox)
                and 0 <= bbox[0] < bbox[2] <= width
                and 0 <= bbox[1] < bbox[3] <= height
            ):
                raise ValueError(f"invalid bbox for {image_id}")
            center_x = (bbox[0] + bbox[2]) / (2 * width)
            center_y = (bbox[1] + bbox[3]) / (2 * height)
            box_width = (bbox[2] - bbox[0]) / width
            box_height = (bbox[3] - bbox[1]) / height
            labels.append(f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")
        if not labels:
            raise ValueError(f"no P.121 instances for {image_id}")

        suffix = source.suffix.lower()
        destination_image = output_root / "images" / "train" / f"{image_id}{suffix}"
        mode = _link_or_copy(source, destination_image)
        transfer_modes[mode] += 1
        destination_label = output_root / "labels" / "train" / f"{image_id}.txt"
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        destination_label.write_text("\n".join(labels) + "\n", encoding="ascii", newline="\n")
        image_count += 1
        instance_count += len(labels)
        converted.append(
            {
                "image_id": image_id,
                "image": destination_image.relative_to(output_root).as_posix(),
                "label": destination_label.relative_to(output_root).as_posix(),
                "image_sha256": _sha256(source),
                "instances": len(labels),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "classes.txt").write_text("P.121\n", encoding="ascii", newline="\n")
    (output_root / "train.txt").write_text(
        "".join(f"{row['image']}\n" for row in converted), encoding="utf-8", newline="\n"
    )
    (output_root / "data_train_only.yaml").write_text(
        "path: .\ntrain: images/train\nnc: 1\nnames:\n  0: P.121\n",
        encoding="utf-8",
        newline="\n",
    )
    with (output_root / "conversion_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in converted:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    report = {
        "source_manifest": str(manifest_path.resolve()),
        "images": image_count,
        "instances": instance_count,
        "class_names": ["P.121"],
        "train_only": True,
        "validation_ready": False,
        "transfer_modes": transfer_modes,
        "warning": "Do not use synthetic images as validation/test or claim final real-world accuracy.",
    }
    (output_root / "conversion_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = convert_p121_manifest_to_yolo(args.manifest, args.data_root, args.output_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

