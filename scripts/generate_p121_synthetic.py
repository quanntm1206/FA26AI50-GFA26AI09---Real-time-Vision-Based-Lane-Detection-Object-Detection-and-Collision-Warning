"""Generate deterministic synthetic P.121 training images from licensed road scenes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import sys
from typing import Iterator, Sequence
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DISTANCE_VALUES = (20, 30, 40, 50, 55, 60, 70, 80, 100)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _BackgroundSource:
    def names(self) -> list[str]:
        raise NotImplementedError

    def read(self, name: str) -> bytes:
        raise NotImplementedError

    def read_label(self, name: str) -> str | None:
        raise NotImplementedError


class _DirectoryBackgrounds(_BackgroundSource):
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

    def read_label(self, name: str) -> str | None:
        label_name = name.replace("/images/", "/labels/")
        if label_name == name and name.startswith("images/"):
            label_name = "labels/" + name[len("images/") :]
        label_path = self.root / PurePosixPath(label_name).with_suffix(".txt")
        return label_path.read_text(encoding="utf-8-sig") if label_path.is_file() else None


class _ZipBackgrounds(_BackgroundSource):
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

    def read_label(self, name: str) -> str | None:
        label_name = name.replace("/images/", "/labels/")
        if label_name == name and name.startswith("images/"):
            label_name = "labels/" + name[len("images/") :]
        label_name = str(PurePosixPath(label_name).with_suffix(".txt"))
        try:
            return self.archive.read(label_name).decode("utf-8-sig")
        except KeyError:
            return None

    def close(self) -> None:
        self.archive.close()


@contextmanager
def _open_backgrounds(path: Path) -> Iterator[_BackgroundSource]:
    if path.is_dir():
        yield _DirectoryBackgrounds(path)
        return
    if path.is_file() and path.suffix.lower() == ".zip":
        source = _ZipBackgrounds(path)
        try:
            yield source
        finally:
            source.close()
        return
    raise ValueError(f"background source must be a directory or ZIP: {path}")


def _font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=size)
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _template_with_value(template: Image.Image, value: int, font_path: Path | None) -> Image.Image:
    sign = template.convert("RGBA").copy()
    width, height = sign.size
    draw = ImageDraw.Draw(sign)
    draw.rectangle(
        (int(width * 0.28), int(height * 0.20), int(width * 0.72), int(height * 0.43)),
        fill=(255, 255, 255, 255),
    )
    text = f"{value}m"
    font = _font(font_path, max(12, int(height * 0.16)))
    box = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    draw.text(
        ((width - text_width) / 2, height * 0.315 - text_height / 2 - box[1]),
        text,
        font=font,
        fill=(0, 0, 0, 255),
    )
    return sign


def _yolo_anchors(label_text: str | None) -> list[tuple[float, float, float, float]]:
    anchors: list[tuple[float, float, float, float]] = []
    for line in (label_text or "").splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        try:
            x, y, width, height = map(float, fields[1:])
        except ValueError:
            continue
        if 0 < x < 1 and 0 < y < 1 and 0 < width <= 1 and 0 < height <= 1:
            anchors.append((x, y, width, height))
    return anchors


def _compose(
    background: Image.Image,
    template: Image.Image,
    *,
    value: int,
    rng: random.Random,
    font_path: Path | None,
    anchor: tuple[float, float, float, float] | None,
) -> tuple[Image.Image, list[int], str]:
    image = background.convert("RGB")
    width, height = image.size
    if width < 160 or height < 120:
        scale = max(160 / width, 120 / height)
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
        width, height = image.size

    sign = _template_with_value(template, value, font_path)
    if anchor is not None:
        _, _, anchor_width, anchor_height = anchor
        target_size = round(max(anchor_width * width, anchor_height * height) * rng.uniform(1.0, 1.35))
        target_size = max(target_size, round(min(width, height) * 0.045))
        target_size = min(target_size, round(min(width, height) * 0.18))
    else:
        target_size = round(min(width, height) * rng.uniform(0.08, 0.16))
    sign = sign.resize((target_size, target_size), Image.Resampling.LANCZOS)
    sign = ImageEnhance.Brightness(sign).enhance(rng.uniform(0.82, 1.12))
    sign = ImageEnhance.Contrast(sign).enhance(rng.uniform(0.90, 1.12))
    sign = sign.rotate(rng.uniform(-8.0, 8.0), resample=Image.Resampling.BICUBIC, expand=True)
    if rng.random() < 0.55:
        sign = sign.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.15, 0.75)))

    alpha_box = sign.getchannel("A").getbbox()
    if alpha_box is None:
        raise ValueError("template has no visible pixels")
    sign = sign.crop(alpha_box)
    sign_width, sign_height = sign.size
    max_x = max(0, width - sign_width)
    max_y = max(0, min(round(height * 0.55), height - sign_height))
    if anchor is not None:
        center_x, center_y, _, _ = anchor
        x = min(max(0, round(center_x * width - sign_width / 2)), max_x)
        y = min(max(0, round(center_y * height - sign_height / 2)), max_y)
        placement = "label_anchor"
    else:
        edge_limit = max(0, round(width * 0.28) - sign_width)
        if rng.random() < 0.5:
            x = rng.randint(0, edge_limit) if edge_limit else 0
        else:
            lower = min(max_x, round(width * 0.72))
            x = rng.randint(lower, max_x) if max_x >= lower else max_x
        y = rng.randint(0, max_y) if max_y else 0
        placement = "roadside_fallback"

    # A simple pole improves context while keeping the entire sign bbox visible.
    composed = image.copy()
    if anchor is None:
        pole = ImageDraw.Draw(composed)
        pole_x = x + sign_width // 2
        pole_width = max(2, sign_width // 28)
        pole.rectangle((pole_x - pole_width // 2, y + sign_height - 2, pole_x + pole_width, height), fill=(105, 105, 105))
    composed.paste(sign, (x, y), sign)
    return composed, [x, y, x + sign_width, y + sign_height], placement


def generate_synthetic_dataset(
    background_source: Path,
    template_path: Path,
    output_root: Path,
    *,
    count: int,
    seed: int,
    data_root: Path,
    font_path: Path | None = None,
) -> dict[str, object]:
    """Generate one image per unique background and return artifact paths."""

    if count <= 0:
        raise ValueError("count must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    template = Image.open(template_path).convert("RGBA")
    rng = random.Random(seed)
    output_images = output_root / "images"
    output_images.mkdir(parents=True, exist_ok=True)

    with _open_backgrounds(background_source) as backgrounds:
        names = backgrounds.names()
        if count > len(names):
            raise ValueError(f"requested {count} samples but only {len(names)} unique backgrounds are available")
        selected = rng.sample(names, count)
        rows: list[dict[str, object]] = []
        for index, background_name in enumerate(selected):
            background_bytes = backgrounds.read(background_name)
            background = Image.open(io.BytesIO(background_bytes))
            anchors = _yolo_anchors(backgrounds.read_label(background_name))
            anchor = anchors[rng.randrange(len(anchors))] if anchors else None
            value = DISTANCE_VALUES[rng.randrange(len(DISTANCE_VALUES))]
            composed, bbox, placement = _compose(
                background,
                template,
                value=value,
                rng=rng,
                font_path=font_path,
                anchor=anchor,
            )
            image_id = f"p121-synthetic-{index:05d}"
            image_path = output_images / f"{image_id}.png"
            composed.save(image_path, format="PNG", optimize=False)
            relative_path = image_path.resolve().relative_to(data_root.resolve()).as_posix()
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": relative_path,
                    "image_sha256": _sha256_file(image_path),
                    "width": composed.width,
                    "height": composed.height,
                    "split": "train",
                    "provenance": {
                        "source_type": "synthetic",
                        "source_id": background_name,
                        "location_group": f"synthetic:{background_name}",
                        "license_or_consent": "approved",
                    },
                    "instances": [
                        {
                            "bbox_xyxy": bbox,
                            "sign_type": "P.121",
                            "distance_value_m": value,
                            "value_legible": True,
                            "occluded": False,
                            "truncated": False,
                            "annotator_id": "synthetic-generator-v1",
                            "review_status": "approved",
                        }
                    ],
                    "generation": {
                        "seed": seed,
                        "background_sha256": _sha256_bytes(background_bytes),
                        "template_sha256": _sha256_file(template_path),
                        "placement": placement,
                    },
                }
            )

    manifest = output_root / "train.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "count": count,
        "seed": seed,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": _sha256_file(manifest),
        "background_source": str(background_source.resolve()),
        "template": str(template_path.resolve()),
        "template_sha256": _sha256_file(template_path),
        "values": dict(sorted((str(value), sum(row["instances"][0]["distance_value_m"] == value for row in rows)) for value in DISTANCE_VALUES)),
    }
    report_path = output_root / "generation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report["report"] = str(report_path.resolve())
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backgrounds", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20260918)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = generate_synthetic_dataset(
        args.backgrounds,
        args.template,
        args.output_root,
        count=args.count,
        seed=args.seed,
        data_root=args.data_root,
        font_path=args.font,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
