import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.validate_lane_legal_release import validate_lane_legal_release


def test_release_validator_cli_can_run_as_documented() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "validate_lane_legal_release.py"), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--manifest" in result.stdout


def _record(root: Path, image_id: str, split: str) -> dict:
    image = root / "images" / split / f"{image_id}.jpg"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(image_id.encode())
    return {
        "image_id": image_id,
        "image_path": image.relative_to(root).as_posix(),
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "width": 960,
        "height": 540,
        "split": split,
        "scene_cluster": f"cluster-{image_id}",
        "provenance": {
            "source_type": "real",
            "source_id": f"source-{image_id}",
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


def _manifest(root: Path) -> Path:
    path = root / "lane_legal.jsonl"
    rows = [_record(root, f"{split}-1", split) for split in ("train", "val", "test")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _agreement(path: Path, *, passed: bool = True) -> Path:
    path.write_text(
        json.dumps(
            {
                "pass": passed,
                "annotators": {"primary": "human-a", "reviewer": "human-b"},
                "reviewed_image_ids_by_split": {
                    "train": ["train-1"],
                    "val": ["val-1"],
                    "test": ["test-1"],
                },
                "adjudication_queue": [] if passed else [{"image_id": "val-1", "reason": "semantic_disagreement"}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_release_gate_accepts_valid_dataset_and_complete_human_qa(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    agreement = _agreement(tmp_path / "agreement.json")

    report = validate_lane_legal_release(
        manifest,
        data_root=tmp_path,
        agreement_reports=[agreement],
        expected_counts={"train": 1, "val": 1, "test": 1},
        required_review_counts={"train": 1, "val": 1, "test": 1},
    )

    assert report["pass"] is True, report["errors"]
    assert report["review_coverage"] == {"test": 1, "train": 1, "val": 1}
    assert report["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_release_gate_rejects_failed_or_unresolved_agreement(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    agreement = _agreement(tmp_path / "agreement.json", passed=False)

    report = validate_lane_legal_release(
        manifest,
        data_root=tmp_path,
        agreement_reports=[agreement],
        expected_counts={"train": 1, "val": 1, "test": 1},
        required_review_counts={"train": 1, "val": 1, "test": 1},
    )

    assert report["pass"] is False
    assert "agreement_failed" in {error["code"] for error in report["errors"]}


def test_release_gate_rejects_missing_review_coverage(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    report = validate_lane_legal_release(
        manifest,
        data_root=tmp_path,
        agreement_reports=[],
        expected_counts={"train": 1, "val": 1, "test": 1},
        required_review_counts={"train": 1, "val": 1, "test": 1},
    )

    codes = {error["code"] for error in report["errors"]}
    assert report["pass"] is False
    assert "agreement_missing" in codes
    assert "review_coverage" in codes
