import hashlib
import json
from pathlib import Path

from scripts.validate_lane_legal_dataset import validate_lane_legal_dataset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(root: Path, image_id: str, split: str, source: str, cluster: str) -> dict:
    image = root / "images" / split / f"{image_id}.jpg"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(f"fixture-{image_id}".encode())
    return {
        "image_id": image_id,
        "image_path": image.relative_to(root).as_posix(),
        "image_sha256": _sha256(image),
        "width": 960,
        "height": 540,
        "split": split,
        "scene_cluster": cluster,
        "provenance": {
            "source_type": "real",
            "source_id": source,
            "license_or_consent": "approved",
        },
        "annotation_status": "approved",
        "markings": [
            {
                "marking_id": "m1",
                "boundary_group_id": "g1",
                "polyline_px": [[100, 500], [140, 200]],
                "color": "white",
                "style": "solid",
                "occluded": False,
                "truncated": False,
                "review_status": "approved",
                "visible_marking_polygon_px": None,
                "near_edge_polyline_px": None,
                "far_edge_polyline_px": None,
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": "g1",
                "marking_ids": ["m1"],
                "multiplicity": "single",
                "ego_relation": "left_boundary",
                "ego_side_marking_id": "m1",
                "direction_role": "same_direction_separator",
            }
        ],
    }


def test_validator_accepts_approved_canonical_records(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, "train-1", "train", "source-1", "cluster-1"),
        _record(tmp_path, "val-1", "val", "source-2", "cluster-2"),
        _record(tmp_path, "test-1", "test", "source-3", "cluster-3"),
    ]
    manifest = tmp_path / "lane_legal.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    report = validate_lane_legal_dataset(manifest, data_root=tmp_path, expected_counts={"train": 1, "val": 1, "test": 1})

    assert report["valid"] is True, report["errors"]
    assert report["summary"]["approved_by_split"] == {"test": 1, "train": 1, "val": 1}
    assert report["summary"]["warning_types"]["lane_departure"] == 3


def test_validator_rejects_scene_cluster_leakage_and_hash_mismatch(tmp_path: Path) -> None:
    train = _record(tmp_path, "train-1", "train", "source-1", "same-road")
    val = _record(tmp_path, "val-1", "val", "source-2", "same-road")
    val["image_sha256"] = "0" * 64
    manifest = tmp_path / "lane_legal.jsonl"
    manifest.write_text(json.dumps(train) + "\n" + json.dumps(val) + "\n", encoding="utf-8")

    report = validate_lane_legal_dataset(manifest, data_root=tmp_path)
    codes = {error["code"] for error in report["errors"]}
    assert "scene_cluster_leakage" in codes
    assert "hash_mismatch" in codes

