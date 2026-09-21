import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from scripts.generate_p121_synthetic import generate_synthetic_dataset
from scripts.validate_p121_dataset import validate_p121_manifests


def _make_backgrounds(root: Path, count: int) -> None:
    root.mkdir(parents=True)
    for index in range(count):
        image = Image.new("RGB", (320, 180), (80 + index, 130, 170))
        ImageDraw.Draw(image).rectangle((0, 120, 320, 180), fill=(60, 60, 60))
        image.save(root / f"bg-{index}.png")


def _make_template(path: Path) -> None:
    image = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((2, 2, 198, 198), fill="red")
    draw.ellipse((30, 30, 170, 170), fill="white")
    draw.rectangle((40, 120, 85, 145), fill="black")
    draw.rectangle((115, 120, 160, 145), fill="black")
    image.save(path)


def test_generator_is_deterministic_and_validator_accepts_output(tmp_path: Path) -> None:
    backgrounds = tmp_path / "backgrounds"
    _make_backgrounds(backgrounds, 4)
    template = tmp_path / "template.png"
    _make_template(template)
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_report = generate_synthetic_dataset(
        backgrounds,
        template,
        first,
        count=3,
        seed=17,
        data_root=tmp_path,
    )
    second_report = generate_synthetic_dataset(
        backgrounds,
        template,
        second,
        count=3,
        seed=17,
        data_root=tmp_path,
    )

    first_rows = [json.loads(line) for line in Path(first_report["manifest"]).read_text().splitlines()]
    second_rows = [json.loads(line) for line in Path(second_report["manifest"]).read_text().splitlines()]
    assert [row["instances"][0]["distance_value_m"] for row in first_rows] == [
        row["instances"][0]["distance_value_m"] for row in second_rows
    ]
    assert [row["image_sha256"] for row in first_rows] == [
        row["image_sha256"] for row in second_rows
    ]

    validation = validate_p121_manifests(
        {"train": Path(first_report["manifest"])},
        data_root=tmp_path,
        expected_counts={"train": 3},
    )
    assert validation["valid"] is True, validation["errors"]


def test_generator_rejects_more_samples_than_unique_backgrounds(tmp_path: Path) -> None:
    backgrounds = tmp_path / "backgrounds"
    _make_backgrounds(backgrounds, 1)
    template = tmp_path / "template.png"
    _make_template(template)

    with pytest.raises(ValueError, match="unique backgrounds"):
        generate_synthetic_dataset(
            backgrounds,
            template,
            tmp_path / "output",
            count=2,
            seed=1,
            data_root=tmp_path,
        )


def test_generator_uses_existing_yolo_sign_as_placement_anchor(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    images = dataset / "images"
    labels = dataset / "labels"
    _make_backgrounds(images, 1)
    labels.mkdir()
    (labels / "bg-0.txt").write_text("0 0.75 0.25 0.10 0.20\n", encoding="utf-8")
    template = tmp_path / "template.png"
    _make_template(template)

    report = generate_synthetic_dataset(
        dataset,
        template,
        tmp_path / "output",
        count=1,
        seed=9,
        data_root=tmp_path,
    )

    row = json.loads(Path(report["manifest"]).read_text().strip())
    x1, y1, x2, y2 = row["instances"][0]["bbox_xyxy"]
    assert abs((x1 + x2) / 2 - 240) <= 20
    assert abs((y1 + y2) / 2 - 45) <= 20
    assert row["generation"]["placement"] == "label_anchor"
