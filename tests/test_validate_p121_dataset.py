import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.validate_p121_dataset import validate_p121_manifests


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(
    image: Path,
    *,
    split: str,
    source_id: str,
    location_group: str,
    source_type: str = "real",
    distance_value_m: int | None = 55,
    value_legible: bool = True,
) -> dict[str, object]:
    return {
        "image_id": f"{split}-{image.stem}",
        "image_path": image.name,
        "image_sha256": _sha256(image),
        "width": 100,
        "height": 80,
        "split": split,
        "provenance": {
            "source_type": source_type,
            "source_id": source_id,
            "location_group": location_group,
            "license_or_consent": "approved",
        },
        "instances": [
            {
                "bbox_xyxy": [10, 10, 50, 60],
                "sign_type": "P.121",
                "distance_value_m": distance_value_m,
                "value_legible": value_legible,
                "occluded": False,
                "truncated": False,
                "annotator_id": "human-a",
                "review_status": "approved",
            }
        ],
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_valid_p121_manifests_pass_and_report_qualified_counts(tmp_path: Path) -> None:
    manifests = {}
    for split in ("train", "val", "test"):
        image = tmp_path / f"{split}.jpg"
        image.write_bytes(split.encode())
        manifest = tmp_path / f"{split}.jsonl"
        _write_jsonl(
            manifest,
            [_record(image, split=split, source_id=f"video-{split}", location_group=f"road-{split}")],
        )
        manifests[split] = manifest

    report = validate_p121_manifests(manifests, data_root=tmp_path)

    assert report["valid"] is True
    assert report["errors"] == []
    assert report["summary"]["images_by_split"] == {"test": 1, "train": 1, "val": 1}
    assert report["summary"]["qualified_numeric_images_by_split"] == {
        "test": 1,
        "train": 1,
        "val": 1,
    }


def test_rejects_invalid_bbox_hash_and_numeric_contract(tmp_path: Path) -> None:
    image = tmp_path / "bad.jpg"
    image.write_bytes(b"image")
    row = _record(
        image,
        split="val",
        source_id="video-a",
        location_group="road-a",
        source_type="synthetic",
        distance_value_m=None,
        value_legible=True,
    )
    row["image_sha256"] = "0" * 64
    row["instances"][0]["bbox_xyxy"] = [50, 10, 10, 60]
    manifest = tmp_path / "val.jsonl"
    _write_jsonl(manifest, [row])

    report = validate_p121_manifests({"val": manifest}, data_root=tmp_path)

    codes = {error["code"] for error in report["errors"]}
    assert report["valid"] is False
    assert {"hash_mismatch", "invalid_bbox", "synthetic_outside_train", "legible_without_value"} <= codes


def test_rejects_duplicate_content_and_location_leakage_across_splits(tmp_path: Path) -> None:
    image = tmp_path / "same.jpg"
    image.write_bytes(b"same-content")
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(
        train,
        [_record(image, split="train", source_id="video-1", location_group="road-1")],
    )
    row = _record(image, split="val", source_id="video-1", location_group="road-1")
    row["image_id"] = "val-copy"
    _write_jsonl(val, [row])

    report = validate_p121_manifests({"train": train, "val": val}, data_root=tmp_path)

    codes = {error["code"] for error in report["errors"]}
    assert "duplicate_image_content" in codes
    assert "group_split_leakage" in codes


def test_expected_counts_make_readiness_explicit(tmp_path: Path) -> None:
    image = tmp_path / "train.jpg"
    image.write_bytes(b"train")
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [_record(image, split="train", source_id="video", location_group="road")],
    )

    report = validate_p121_manifests(
        {"train": manifest},
        data_root=tmp_path,
        expected_counts={"train": 150},
    )

    assert report["valid"] is False
    assert any(error["code"] == "count_mismatch" for error in report["errors"])


def test_cli_writes_report_and_fails_for_invalid_dataset(tmp_path: Path) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    manifest = tmp_path / "test.jsonl"
    row = _record(image, split="test", source_id="video", location_group="road")
    row["instances"][0]["distance_value_m"] = None
    row["instances"][0]["value_legible"] = False
    _write_jsonl(manifest, [row])
    report_path = tmp_path / "report.json"
    project = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            str(project / "scripts" / "validate_p121_dataset.py"),
            "--test",
            str(manifest),
            "--data-root",
            str(tmp_path),
            "--report",
            str(report_path),
            "--expected-test",
            "50",
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert any(error["code"] == "non_numeric_evaluation_image" for error in report["errors"])
    assert any(error["code"] == "count_mismatch" for error in report["errors"])
