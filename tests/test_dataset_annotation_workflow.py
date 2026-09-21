import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.convert_p121_to_yolo import convert_p121_manifest_to_yolo
from scripts.prepare_cvat_lane_legal import prepare_cvat_packages


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), color).save(path)


def test_p121_converter_writes_deterministic_train_only_yolo_package(tmp_path: Path) -> None:
    source = tmp_path / "source"
    first_image = source / "images" / "a.png"
    second_image = source / "images" / "b.png"
    _image(first_image, (10, 20, 30))
    _image(second_image, (40, 50, 60))
    rows = [
        {
            "image_id": "a",
            "image_path": "images/a.png",
            "width": 100,
            "height": 80,
            "split": "train",
            "instances": [{"bbox_xyxy": [10, 20, 50, 60], "sign_type": "P.121"}],
        },
        {
            "image_id": "b",
            "image_path": "images/b.png",
            "width": 100,
            "height": 80,
            "split": "train",
            "instances": [{"bbox_xyxy": [20, 10, 80, 50], "sign_type": "P.121"}],
        },
    ]
    manifest = source / "train.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = convert_p121_manifest_to_yolo(manifest, source, tmp_path / "yolo")

    assert report["images"] == 2
    assert report["instances"] == 2
    assert report["train_only"] is True
    assert (tmp_path / "yolo" / "labels" / "train" / "a.txt").read_text().strip() == (
        "0 0.300000 0.500000 0.400000 0.500000"
    )
    assert (tmp_path / "yolo" / "classes.txt").read_text().strip() == "P.121"
    yaml_text = (tmp_path / "yolo" / "data_train_only.yaml").read_text()
    assert "train: images/train" in yaml_text
    assert "val:" not in yaml_text


def test_cvat_packager_separates_test_and_builds_double_review_tasks(tmp_path: Path) -> None:
    root = tmp_path / "lane"
    rows = []
    for split, count in (("train", 5), ("val", 2), ("test", 2)):
        for index in range(count):
            image = root / "images" / split / f"{split}-{index}.jpg"
            _image(image, (index * 20, 100, 150))
            rows.append(
                {
                    "image_id": image.stem,
                    "image_path": image.relative_to(root).as_posix(),
                    "split": split,
                    "provenance": {
                        "source_id": f"source-{split}-{index}",
                        "location_group": f"group-{split}-{index}",
                    },
                }
            )
    manifest = root / "candidate_manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = prepare_cvat_packages(manifest, root, tmp_path / "cvat", seed=7, train_review_ratio=0.2)

    assert report["task_counts"] == {
        "test_primary": 2,
        "test_review": 2,
        "train_primary": 5,
        "train_review": 1,
        "val_primary": 2,
        "val_review": 2,
    }
    public_zip = tmp_path / "cvat" / "public" / "train_primary.zip"
    sealed_zip = tmp_path / "cvat" / "sealed_test" / "test_primary.zip"
    assert public_zip.is_file()
    assert sealed_zip.is_file()
    assert not (tmp_path / "cvat" / "public" / "test_primary.zip").exists()
    labels_path = tmp_path / "cvat" / "cvat_labels.json"
    assert labels_path.is_file()
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    assert [label["name"] for label in labels] == [
        "lane_marking",
        "lane_marking_polygon",
        "lane_near_edge",
        "lane_far_edge",
    ]
    lane_attributes = {attribute["name"] for attribute in labels[0]["attributes"]}
    assert {
        "marking_id",
        "boundary_group_id",
        "color",
        "style",
        "multiplicity",
        "ego_relation",
        "ego_side",
        "direction_role",
        "truncated",
        "review_status",
    } <= lane_attributes
    task_index = json.loads((tmp_path / "cvat" / "task_index.json").read_text(encoding="utf-8"))
    assert task_index["label_schema"] == "cvat_labels.json"
    with ZipFile(public_zip) as archive:
        assert len([name for name in archive.namelist() if name.startswith("images/")]) == 5
        assert "task_manifest.jsonl" in archive.namelist()
