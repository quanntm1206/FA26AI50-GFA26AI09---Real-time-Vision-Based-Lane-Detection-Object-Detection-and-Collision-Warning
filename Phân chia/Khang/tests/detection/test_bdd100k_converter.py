import json
from pathlib import Path

import pytest

from adas_baselines.detection.bdd100k import BDD100K_CLASSES, convert_bdd100k_json, validate_disjoint_manifests


def _write_annotations(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records), encoding="utf-8")


def test_official_class_mapping_is_stable() -> None:
    assert BDD100K_CLASSES == (
        "pedestrian",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
        "traffic light",
        "traffic sign",
    )


def test_conversion_is_deterministic_and_does_not_copy_images(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    for name in ("b.jpg", "a.jpg"):
        (image_root / name).write_bytes(b"not-an-image")
    records = [
        {"name": "b.jpg", "labels": [{"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 64, "y2": 36}}]},
        {"name": "a.jpg", "labels": [{"category": "pedestrian", "box2d": {"x1": 64, "y1": 36, "x2": 128, "y2": 72}}]},
    ]
    annotations_a = tmp_path / "a.json"
    annotations_b = tmp_path / "b.json"
    _write_annotations(annotations_a, records)
    _write_annotations(annotations_b, list(reversed(records)))

    first = convert_bdd100k_json(annotations_a, image_root, tmp_path / "out-a", image_size=(128, 72))
    second = convert_bdd100k_json(annotations_b, image_root, tmp_path / "out-b", image_size=(128, 72))

    assert first.manifest_path.read_bytes() == second.manifest_path.read_bytes()
    assert (first.labels_dir / "a.txt").read_text(encoding="utf-8") == "0 0.750000 0.750000 0.500000 0.500000\n"
    assert (first.labels_dir / "b.txt").read_text(encoding="utf-8") == "2 0.250000 0.250000 0.500000 0.500000\n"
    assert not (tmp_path / "out-a" / "images").exists()


def test_boxes_are_clipped_and_invalid_boxes_are_reported(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    (image_root / "frame.jpg").write_bytes(b"x")
    annotations = tmp_path / "labels.json"
    _write_annotations(
        annotations,
        [{
            "name": "frame.jpg",
            "labels": [
                {"category": "truck", "box2d": {"x1": -10, "y1": 10, "x2": 60, "y2": 120}},
                {"category": "car", "box2d": {"x1": 150, "y1": 0, "x2": 160, "y2": 10}},
                {"category": "car", "box2d": {"x1": 20, "y1": 20, "x2": 20, "y2": 30}},
                {"category": "drivable area", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
            ],
        }],
    )

    result = convert_bdd100k_json(annotations, image_root, tmp_path / "out", image_size=(100, 100))
    report = json.loads(result.report_path.read_text(encoding="utf-8"))

    assert (result.labels_dir / "frame.txt").read_text(encoding="utf-8") == "3 0.300000 0.550000 0.600000 0.900000\n"
    assert report["clipped_boxes"] == 1
    assert report["rejected_boxes"] == 2
    assert report["ignored_labels"] == 1


def test_missing_images_are_reported_and_have_no_label_file(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    annotations = tmp_path / "labels.json"
    _write_annotations(
        annotations,
        [{"name": "missing.jpg", "labels": [{"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}]}],
    )

    result = convert_bdd100k_json(annotations, image_root, tmp_path / "out", image_size=(100, 100))
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert report["missing_images"] == ["missing.jpg"]
    assert manifest["images"] == []
    assert list(result.labels_dir.glob("*.txt")) == []


def test_existing_generated_output_is_rejected_to_prevent_stale_label_leakage(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    (image_root / "old.jpg").write_bytes(b"x")
    annotations = tmp_path / "labels.json"
    _write_annotations(annotations, [{"name": "old.jpg", "labels": []}])
    output_root = tmp_path / "out"
    convert_bdd100k_json(annotations, image_root, output_root, image_size=(100, 100))

    _write_annotations(annotations, [])
    with pytest.raises(FileExistsError, match="fresh output directory"):
        convert_bdd100k_json(annotations, image_root, output_root, image_size=(100, 100))


def test_images_that_map_to_the_same_yolo_label_are_rejected_before_writing(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    for name in ("frame.jpg", "frame.png"):
        (image_root / name).write_bytes(b"x")
    annotations = tmp_path / "labels.json"
    _write_annotations(annotations, [{"name": "frame.jpg", "labels": []}, {"name": "frame.png", "labels": []}])
    output_root = tmp_path / "out"

    with pytest.raises(ValueError, match="same YOLO label"):
        convert_bdd100k_json(annotations, image_root, output_root, image_size=(100, 100))
    assert not output_root.exists()


def test_split_manifests_reject_image_overlap(tmp_path: Path) -> None:
    train = tmp_path / "train.json"
    val = tmp_path / "val.json"
    train.write_text(json.dumps({"images": [{"image": "shared.jpg"}]}), encoding="utf-8")
    val.write_text(json.dumps({"images": [{"image": "shared.jpg"}]}), encoding="utf-8")

    with pytest.raises(ValueError, match="data leakage.*shared.jpg"):
        validate_disjoint_manifests({"train": train, "val": val})
