import json
from pathlib import Path
import subprocess
import sys

from scripts.build_upload_packages import (
    build_khang_package,
    build_shared_package,
    build_triet_package,
    verify_package,
)


def _write(path: Path, content: str = "payload") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_json(path: Path, value: object) -> None:
    _write(path, json.dumps(value))


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    _write(path, "".join(json.dumps(row) + "\n" for row in rows))


def test_script_can_run_directly() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "build_upload_packages.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--data-root" in result.stdout
    assert "--target-root" in result.stdout


def test_triet_package_uses_relative_yolo_layout_and_excludes_unlisted_train(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    bdd = data_root / "canonical" / "BDD100K"
    _write(bdd / "images" / "100k" / "train" / "labeled.jpg")
    _write(bdd / "images" / "100k" / "train" / "unlabeled.jpg")
    _write(bdd / "images" / "100k" / "val" / "valid.jpg")
    _write(bdd / "yolo" / "train" / "labels" / "labeled.txt", "2 0.5 0.5 0.2 0.2")
    _write(bdd / "yolo" / "val" / "labels" / "valid.txt", "2 0.5 0.5 0.2 0.2")
    _write_json(
        bdd / "yolo" / "train" / "manifest.json",
        {"classes": ["car"], "image_size": {"width": 10, "height": 10}, "images": [
            {"image": "labeled.jpg", "label": "labels/labeled.txt", "box_count": 1}
        ]},
    )
    _write_json(
        bdd / "yolo" / "val" / "manifest.json",
        {"classes": ["car"], "image_size": {"width": 10, "height": 10}, "images": [
            {"image": "valid.jpg", "label": "labels/valid.txt", "box_count": 1}
        ]},
    )
    _write_json(bdd / "yolo" / "train" / "report.json", {"converted_images": 1})
    _write_json(bdd / "yolo" / "val" / "report.json", {"converted_images": 1})

    package = tmp_path / "triet"
    summary = build_triet_package(data_root, package, mode="copy", hash_mode="none")

    assert summary["datasets"]["BDD100K"]["train_labeled"] == 1
    assert (package / "canonical" / "BDD100K" / "images" / "100k" / "train" / "labeled.jpg").exists()
    assert not (package / "canonical" / "BDD100K" / "images" / "100k" / "train" / "unlabeled.jpg").exists()
    yaml_text = (package / "bdd100k.yaml").read_text(encoding="utf-8")
    assert "path: canonical/BDD100K" in yaml_text
    assert str(tmp_path) not in yaml_text
    assert verify_package(package, full=False)["status"] == "READY"


def test_shared_package_contains_dev_val_payload_but_keeps_test_sealed(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    tracking = data_root / "canonical" / "KITTI" / "Tracking" / "training"
    for sequence in ("0000", "0001", "0002"):
        _write(tracking / "image_02" / sequence / "000000.png")
        _write(tracking / "label_02" / f"{sequence}.txt")
        _write(tracking / "calib" / f"{sequence}.txt")
    integration = data_root / "canonical" / "Integration"
    for split, sequence in (("dev", "0000"), ("val", "0001"), ("test", "0002")):
        _write_jsonl(integration / split / "manifest.jsonl", [{
            "calibration": f"canonical/KITTI/Tracking/training/calib/{sequence}.txt",
            "dataset": "KITTI Tracking",
            "frame_id": "000000",
            "frame_index": 0,
            "image": f"canonical/KITTI/Tracking/training/image_02/{sequence}/000000.png",
            "label": f"canonical/KITTI/Tracking/training/label_02/{sequence}.txt",
            "sequence_id": sequence,
            "split": split,
            "timestamp_seconds": None,
            "timestamp_status": "not_in_downloaded_package",
        }])

    package = tmp_path / "shared"
    summary = build_shared_package(data_root, package, mode="copy", hash_mode="none")

    assert summary["datasets"]["Integration"] == {"dev": 1, "val": 1, "test_included": False}
    assert (package / "canonical" / "Integration" / "dev" / "manifest.jsonl").exists()
    assert (package / "canonical" / "Integration" / "val" / "manifest.jsonl").exists()
    assert not (package / "canonical" / "Integration" / "test").exists()
    assert not (package / "canonical" / "KITTI" / "Tracking" / "training" / "image_02" / "0002").exists()
    assert "dt_s: null" in (package / "configs" / "timebase.template.yaml").read_text(encoding="utf-8")
    assert verify_package(package, full=False)["status"] == "READY"


def test_khang_package_excludes_unlabeled_kitti_test_payload(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    canonical = data_root / "canonical"
    _write(canonical / "KITTI" / "Depth" / "depth_selection" / "val_selection_cropped" / "image" / "frame.png")
    _write(canonical / "KITTI" / "Depth" / "depth_selection" / "test_depth_completion_anonymous" / "image" / "hidden.png")
    _write(canonical / "KITTI" / "Depth" / "depth_devkit" / "README.txt")
    _write(canonical / "KITTI" / "Depth" / "manifests" / "depth_val.jsonl", "{}\n")
    _write(canonical / "KITTI" / "Object" / "training" / "image_2" / "000000.png")
    _write(canonical / "KITTI" / "Object" / "testing" / "image_2" / "000001.png")
    _write(canonical / "KITTI" / "Object" / "manifests" / "object_train.jsonl", "{}\n")
    _write(canonical / "CCD" / "videos" / "train" / "clip.mp4")

    package = tmp_path / "khang"
    build_khang_package(data_root, package, mode="copy", hash_mode="none")

    assert (package / "canonical" / "KITTI" / "Depth" / "depth_selection" / "val_selection_cropped" / "image" / "frame.png").exists()
    assert not (package / "canonical" / "KITTI" / "Depth" / "depth_selection" / "test_depth_completion_anonymous").exists()
    assert (package / "canonical" / "KITTI" / "Object" / "training" / "image_2" / "000000.png").exists()
    assert not (package / "canonical" / "KITTI" / "Object" / "testing").exists()
    assert verify_package(package, full=False)["status"] == "READY"


def test_generated_view_script_merges_member_and_shared_mount_points(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    bdd = data_root / "canonical" / "BDD100K"
    _write(bdd / "images" / "100k" / "train" / "frame.jpg")
    _write(bdd / "images" / "100k" / "val" / "frame.jpg")
    _write(bdd / "yolo" / "train" / "labels" / "frame.txt")
    _write(bdd / "yolo" / "val" / "labels" / "frame.txt")
    manifest = {
        "classes": ["car"],
        "image_size": {"width": 10, "height": 10},
        "images": [{"image": "frame.jpg", "label": "labels/frame.txt", "box_count": 0}],
    }
    _write_json(bdd / "yolo" / "train" / "manifest.json", manifest)
    _write_json(bdd / "yolo" / "val" / "manifest.json", manifest)

    member = tmp_path / "member"
    build_triet_package(data_root, member, mode="copy", hash_mode="none")
    shared = tmp_path / "shared"
    (shared / "canonical" / "Integration").mkdir(parents=True)
    _write_json(shared / "mount_points.json", {"mount_points": ["canonical/Integration"]})

    output = tmp_path / "view"
    result = subprocess.run(
        [
            sys.executable,
            str(member / "prepare_member_view.py"),
            "--package-root",
            str(member),
            "--package-root",
            str(shared),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output / "canonical" / "BDD100K").resolve() == (member / "canonical" / "BDD100K").resolve()
    assert (output / "canonical" / "Integration").resolve() == (shared / "canonical" / "Integration").resolve()
