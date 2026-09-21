import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.audit_expansion_datasets import audit_bdd_lane, audit_mtsd


TARGET = "regulatory--minimum-safe-distance--g1"


def _mtsd_annotation(label: str, bbox: dict[str, int]) -> dict[str, object]:
    return {
        "width": 1280,
        "height": 720,
        "objects": [{"label": label, "bbox": bbox}],
    }


def test_audit_mtsd_counts_target_by_official_split(tmp_path: Path) -> None:
    root = tmp_path / "mtsd"
    (root / "annotations").mkdir(parents=True)
    (root / "splits").mkdir()
    (root / "splits" / "train.txt").write_text("train-image\n", encoding="utf-8")
    (root / "splits" / "val.txt").write_text("val-image\n", encoding="utf-8")
    (root / "splits" / "test.txt").write_text("test-image\n", encoding="utf-8")
    (root / "annotations" / "train-image.json").write_text(
        json.dumps(_mtsd_annotation(TARGET, {"xmin": 1, "ymin": 2, "xmax": 50, "ymax": 60})),
        encoding="utf-8",
    )
    (root / "annotations" / "val-image.json").write_text(
        json.dumps(
            {
                "width": 1280,
                "height": 720,
                "objects": [
                    {"label": TARGET, "bbox": {"xmin": 3, "ymin": 4, "xmax": 40, "ymax": 50}},
                    {"label": TARGET, "bbox": {"xmin": 5, "ymin": 6, "xmax": 45, "ymax": 55}},
                ],
            }
        ),
        encoding="utf-8",
    )
    (root / "annotations" / "test-image.json").write_text(
        json.dumps(_mtsd_annotation("other-sign", {"xmin": 1, "ymin": 1, "xmax": 10, "ymax": 10})),
        encoding="utf-8",
    )

    summary, candidates = audit_mtsd(root, target_label=TARGET)

    assert summary["annotation_files"] == 3
    assert summary["target_images"] == 2
    assert summary["target_instances"] == 3
    assert summary["target_images_by_split"] == {"train": 1, "val": 1}
    assert summary["target_instances_by_split"] == {"train": 1, "val": 2}
    assert summary["invalid_target_boxes"] == 0
    assert {row["image_id"] for row in candidates} == {"train-image", "val-image"}


def test_audit_mtsd_reads_zip_and_rejects_split_overlap(tmp_path: Path) -> None:
    archive = tmp_path / "mtsd.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("release/splits/train.txt", "same-image\n")
        handle.writestr("release/splits/val.txt", "same-image\n")
        handle.writestr("release/splits/test.txt", "")
        handle.writestr(
            "release/annotations/same-image.json",
            json.dumps(_mtsd_annotation(TARGET, {"xmin": 1, "ymin": 1, "xmax": 4, "ymax": 4})),
        )

    with pytest.raises(ValueError, match="split overlap"):
        audit_mtsd(archive, target_label=TARGET)


def test_audit_bdd_lane_counts_verified_schema_attributes(tmp_path: Path) -> None:
    labels = tmp_path / "lane_labels.json"
    labels.write_text(
        json.dumps(
            [
                {
                    "name": "frame-a.jpg",
                    "labels": [
                        {
                            "category": "double yellow",
                            "attributes": {
                                "laneStyle": "solid",
                                "laneDirection": "parallel",
                            },
                            "poly2d": [{"vertices": [[1, 2], [3, 4]]}],
                        },
                        {"category": "car", "attributes": {}},
                    ],
                },
                {
                    "name": "frame-b.jpg",
                    "labels": [
                        {
                            "category": "single white",
                            "attributes": {
                                "laneStyle": "dashed",
                                "laneDirection": "parallel",
                            },
                            "poly2d": [{"vertices": [[5, 6], [7, 8]]}],
                        }
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )

    summary = audit_bdd_lane(labels)

    assert summary["frames"] == 2
    assert summary["frames_with_lane_labels"] == 2
    assert summary["lane_labels"] == 2
    assert summary["categories"] == {"double yellow": 1, "single white": 1}
    assert summary["styles"] == {"dashed": 1, "solid": 1}
    assert summary["directions"] == {"parallel": 2}
    assert summary["explicit_ego_side_labels"] == 0
    assert summary["explicit_crossing_allowed_labels"] == 0


def test_audit_bdd_lane_supports_legacy_official_archive_shape(tmp_path: Path) -> None:
    archive = tmp_path / "bdd100k_labels.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr(
            "100k/train/frame-a.json",
            json.dumps(
                {
                    "name": "frame-a",
                    "frames": [
                        {
                            "objects": [
                                {
                                    "category": "lane/single yellow",
                                    "attributes": {"style": "dashed", "direction": "parallel"},
                                    "poly2d": [[1, 2, "L"], [3, 4, "L"]],
                                },
                                {"category": "car", "attributes": {}},
                            ]
                        }
                    ],
                }
            ),
        )

    summary = audit_bdd_lane(archive)

    assert summary["frames"] == 1
    assert summary["frames_with_lane_labels"] == 1
    assert summary["lane_labels"] == 1
    assert summary["categories"] == {"single yellow": 1}
    assert summary["styles"] == {"dashed": 1}
    assert summary["directions"] == {"parallel": 1}
    assert summary["frames_by_split"] == {"train": 1}
    assert summary["frames_with_lane_labels_by_split"] == {"train": 1}
    assert summary["lane_labels_by_split"] == {"train": 1}


def test_audit_cli_writes_json_and_candidate_manifest(tmp_path: Path) -> None:
    root = tmp_path / "mtsd"
    (root / "annotations").mkdir(parents=True)
    (root / "splits").mkdir()
    for split in ("train", "val", "test"):
        (root / "splits" / f"{split}.txt").write_text(
            "image\n" if split == "train" else "", encoding="utf-8"
        )
    (root / "annotations" / "image.json").write_text(
        json.dumps(_mtsd_annotation(TARGET, {"xmin": 1, "ymin": 1, "xmax": 5, "ymax": 5})),
        encoding="utf-8",
    )
    output = tmp_path / "audit"
    project = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            str(project / "scripts" / "audit_expansion_datasets.py"),
            "--mtsd",
            str(root),
            "--output-dir",
            str(output),
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output / "mtsd_audit.json").is_file()
    rows = [json.loads(line) for line in (output / "mtsd_p121_candidates.jsonl").read_text().splitlines()]
    assert rows[0]["image_id"] == "image"
