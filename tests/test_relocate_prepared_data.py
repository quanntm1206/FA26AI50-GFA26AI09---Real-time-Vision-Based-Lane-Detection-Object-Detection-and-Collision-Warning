import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from scripts.relocate_prepared_data import (
    build_integration_manifests,
    copy_tree_resumable,
    extract_tracking_archives,
    hash_source_archives,
    structural_tree_hash,
)


def test_relocation_script_can_run_directly() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "relocate_prepared_data.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--target-root" in result.stdout


def test_copy_tree_resumable_copies_once_and_rejects_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "frame.txt").write_text("abc", encoding="utf-8")

    first = copy_tree_resumable(source, destination)
    second = copy_tree_resumable(source, destination)

    assert first == {"copied": 1, "skipped": 0, "bytes_copied": 3}
    assert second == {"copied": 0, "skipped": 1, "bytes_copied": 0}
    (destination / "nested" / "frame.txt").write_text("wrong", encoding="utf-8")
    try:
        copy_tree_resumable(source, destination)
    except FileExistsError as error:
        assert "size mismatch" in str(error)
    else:
        raise AssertionError("a mismatched destination file must fail closed")


def test_extract_tracking_archives_accepts_misnamed_image_archive(tmp_path: Path) -> None:
    archive_root = tmp_path / "archives"
    destination = tmp_path / "tracking"
    archive_root.mkdir()
    archives = {
        "data_depth_selection.zip": {"training/image_02/0000/000000.png": b"image"},
        "data_tracking_calib.zip": {"training/calib/0000.txt": b"calib"},
        "data_tracking_label_2.zip": {"training/label_02/0000.txt": b"label"},
        "devkit_tracking.zip": {"devkit/readme.txt": b"devkit"},
    }
    for name, members in archives.items():
        with ZipFile(archive_root / name, "w") as archive:
            for member, content in members.items():
                archive.writestr(member, content)

    report = extract_tracking_archives(archive_root, destination)

    assert (destination / "training" / "image_02" / "0000" / "000000.png").is_file()
    assert report["data_depth_selection.zip"]["logical_role"] == "tracking_images"
    assert report["data_depth_selection.zip"]["sha256"]


def test_integration_manifests_split_by_sequence_without_payload_copy(tmp_path: Path) -> None:
    tracking = tmp_path / "canonical" / "KITTI" / "Tracking"
    for sequence in ("0000", "0001", "0002", "0003", "0004", "0005"):
        sequence_root = tracking / "training" / "image_02" / sequence
        sequence_root.mkdir(parents=True)
        (sequence_root / "000000.png").write_bytes(b"image")
        (tracking / "training" / "label_02").mkdir(parents=True, exist_ok=True)
        (tracking / "training" / "label_02" / f"{sequence}.txt").write_text("", encoding="utf-8")
        (tracking / "training" / "calib").mkdir(parents=True, exist_ok=True)
        (tracking / "training" / "calib" / f"{sequence}.txt").write_text("", encoding="utf-8")

    integration = tmp_path / "canonical" / "Integration"
    summary = build_integration_manifests(tracking, integration, seed=42)

    assigned_sequences: set[str] = set()
    for split in ("dev", "val", "test"):
        manifest = integration / split / "manifest.jsonl"
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        split_sequences = {row["sequence_id"] for row in rows}
        assert assigned_sequences.isdisjoint(split_sequences)
        assigned_sequences.update(split_sequences)
        assert all("canonical/KITTI/Tracking" in row["image"] for row in rows)
    assert assigned_sequences == {"0000", "0001", "0002", "0003", "0004", "0005"}
    assert summary["payload_files_copied"] == 0


def test_structural_tree_hash_is_deterministic_and_path_sensitive(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "a.txt").write_bytes(b"abc")
    first = structural_tree_hash(root)
    second = structural_tree_hash(root)
    assert first == second

    (root / "a.txt").rename(root / "b.txt")
    assert structural_tree_hash(root) != first


def test_source_archive_hashes_preserve_name_size_and_sha256(tmp_path: Path) -> None:
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"archive")

    rows = hash_source_archives([archive], base_root=tmp_path)

    assert rows == [
        {
            "source_path": "source.zip",
            "size_bytes": 7,
            "sha256": "0eb3e36bfb24dcd9bb1d1bece1531216b59539a8fde17ee80224af0653c92aa3",
        }
    ]
