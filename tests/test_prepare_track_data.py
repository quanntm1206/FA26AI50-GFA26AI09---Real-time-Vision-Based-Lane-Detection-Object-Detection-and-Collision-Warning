import json
import io
import os
from pathlib import Path
import tarfile
from zipfile import ZipFile

import pytest

from scripts.prepare_track_data import (
    ArchiveLayoutError,
    CcdEntry,
    _bdd_image_selector,
    _bdd_jsonl_records,
    _culane_manifest_records,
    extract_selected_tar,
    extract_selected_zip,
    split_ccd_entries,
    write_jsonl,
)


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def test_safe_extraction_rejects_parent_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    _write_zip(archive, {"../outside.txt": b"bad"})

    with pytest.raises(ArchiveLayoutError, match="unsafe archive member"):
        extract_selected_zip(archive, tmp_path / "out", lambda name: Path(name))

    assert not (tmp_path / "outside.txt").exists()


def test_safe_extraction_is_resumable_but_rejects_size_mismatch(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    _write_zip(archive, {"root/frame.txt": b"abc"})
    output = tmp_path / "out"
    selector = lambda name: Path(name).relative_to("root")

    first = extract_selected_zip(archive, output, selector)
    second = extract_selected_zip(archive, output, selector)

    assert first.extracted == 1
    assert second.skipped == 1
    (output / "frame.txt").write_bytes(b"wrong-size")
    with pytest.raises(FileExistsError, match="size mismatch"):
        extract_selected_zip(archive, output, selector)


@pytest.mark.skipif(os.name != "nt", reason="Windows long-path regression")
def test_safe_extraction_supports_a_full_path_longer_than_260_chars(tmp_path: Path) -> None:
    filename = "x" * 180 + ".txt"
    archive = tmp_path / "long.zip"
    _write_zip(archive, {filename: b"long-path"})
    destination = tmp_path / "out"

    extract_selected_zip(archive, destination, lambda name: Path(name))

    target = destination / filename
    assert os.path.isfile("\\\\?\\" + str(target.resolve()))


def test_safe_tar_extraction_rejects_parent_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar.gz"
    _write_tar(archive, {"../outside.txt": b"bad"})

    with pytest.raises(ArchiveLayoutError, match="unsafe archive member"):
        extract_selected_tar(archive, tmp_path / "out", lambda name: Path(name))

    assert not (tmp_path / "outside.txt").exists()


def test_tar_extraction_can_apply_authoritative_annotation_update(tmp_path: Path) -> None:
    archive = tmp_path / "annotations.tar.gz"
    _write_tar(archive, {"driver/frame.lines.txt": b"new annotation"})
    output = tmp_path / "out"
    target = output / "driver" / "frame.lines.txt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old annotation")

    stats = extract_selected_tar(
        archive,
        output,
        lambda name: Path(name),
        overwrite=True,
    )

    assert stats.extracted == 1
    assert target.read_bytes() == b"new annotation"


def test_ccd_split_preserves_official_test_and_stratifies_validation() -> None:
    official_train = tuple(
        CcdEntry(f"positive/{index:06d}.npz", 1) for index in range(10)
    ) + tuple(CcdEntry(f"negative/{index:06d}.npz", 0) for index in range(20))
    official_test = (
        CcdEntry("positive/999999.npz", 1),
        CcdEntry("negative/999999.npz", 0),
    )

    first = split_ccd_entries(official_train, official_test, seed=42, val_fraction=0.2)
    second = split_ccd_entries(official_train, official_test, seed=42, val_fraction=0.2)

    assert first == second
    assert len(first["train"]) == 24
    assert len(first["val"]) == 6
    assert first["test"] == official_test
    assert sum(entry.label for entry in first["val"]) == 2
    assert {entry.feature_path for entry in first["train"]}.isdisjoint(
        entry.feature_path for entry in first["val"]
    )


def test_write_jsonl_is_sorted_and_repeatable(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    records = ({"split": "train", "video": "b.mp4"}, {"video": "a.mp4", "split": "train"})

    write_jsonl(path, records)
    first = path.read_bytes()
    write_jsonl(path, records)

    assert path.read_bytes() == first
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0]) == records[0]


def test_bdd_selector_flattens_packaging_subdirectories() -> None:
    member = "bdd100k/bdd100k/images/100k/train/trainA/frame.jpg"

    assert _bdd_image_selector(member) == Path("images/100k/train/frame.jpg")


def test_bdd_manifest_keeps_official_images_but_marks_missing_annotations(tmp_path: Path) -> None:
    dataset = tmp_path / "BDD100K"
    image_root = dataset / "images" / "100k" / "train"
    image_root.mkdir(parents=True)
    (image_root / "annotated.jpg").write_bytes(b"a")
    (image_root / "without-record.jpg").write_bytes(b"b")
    converter_root = dataset / "yolo" / "train"
    converter_root.mkdir(parents=True)
    converter_manifest = converter_root / "manifest.json"
    converter_manifest.write_text(
        json.dumps(
            {
                "images": [
                    {"box_count": 1, "image": "annotated.jpg", "label": "labels/annotated.txt"}
                ]
            }
        ),
        encoding="utf-8",
    )

    records = _bdd_jsonl_records(dataset, "train", converter_manifest)

    assert len(records) == 2
    assert records[0]["labeled"] is True
    assert records[1]["label"] is None
    assert records[1]["labeled"] is False


def test_culane_manifest_records_preserve_official_paths_and_lane_presence(tmp_path: Path) -> None:
    dataset = tmp_path / "CULane"
    image = dataset / "driver_23_30frame" / "clip" / "00000.jpg"
    annotation = image.with_suffix(".lines.txt")
    segmentation = dataset / "laneseg_label_w16" / "driver_23_30frame" / "clip" / "00000.png"
    for path in (image, annotation, segmentation):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    official_list = dataset / "list" / "train_gt.txt"
    official_list.parent.mkdir(parents=True)
    official_list.write_text(
        "/driver_23_30frame/clip/00000.jpg "
        "/laneseg_label_w16/driver_23_30frame/clip/00000.png 1 0 1 0\n",
        encoding="utf-8",
    )

    records = _culane_manifest_records(dataset, "train", official_list)

    assert records == [
        {
            "annotation": "driver_23_30frame/clip/00000.lines.txt",
            "image": "driver_23_30frame/clip/00000.jpg",
            "lane_presence": [1, 0, 1, 0],
            "scenario": None,
            "segmentation": "laneseg_label_w16/driver_23_30frame/clip/00000.png",
            "split": "train",
        }
    ]
