import json
from pathlib import Path

import pytest

from scripts.machine_screen_lane_legal import select_machine_screened_manifest


def _write_manifest(path: Path) -> None:
    rows = []
    for split, count in (("train", 4), ("val", 3), ("test", 3)):
        for index in range(count):
            rows.append(
                {
                    "image_id": f"{split}-{index}",
                    "image_path": f"images/{split}/{split}-{index}.jpg",
                    "source_member": f"source/{split}/{index}.jpg",
                    "proposed_split": split,
                    "scene_cluster": f"{split}-cluster-{index // 2}",
                    "width": 100,
                    "height": 50,
                    "screening_status": "pending",
                    "annotation_status": "pending",
                    "markings": [],
                    "boundary_groups": [],
                    "selection": {
                        "lane_visibility_score": 100 - index,
                        "sharpness": 50 - index,
                        "model_mean_confidence": 0.0,
                        "quality_reasons": ["LOW_SHARPNESS"] if index == count - 1 else [],
                    },
                }
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_machine_screening_is_deterministic_and_separate_from_human_review(tmp_path: Path) -> None:
    source = tmp_path / "candidates.jsonl"
    output = tmp_path / "selected.jsonl"
    _write_manifest(source)

    report = select_machine_screened_manifest(
        source,
        output,
        targets={"train": 2, "val": 1, "test": 1},
        agent_id="lane-screen-v1",
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["release_class"] == "machine-reviewed/provisional"
    assert report["selected_counts"] == {"test": 1, "train": 2, "val": 1}
    assert [row["image_id"] for row in rows] == ["train-0", "train-1", "val-0", "test-0"]
    assert all(row["screening_status"] == "machine_approved" for row in rows)
    assert all(row["split"] == row["proposed_split"] for row in rows)
    assert all(row["annotation_status"] == "machine_pending" for row in rows)
    assert all(row["machine_screening"]["agent_id"] == "lane-screen-v1" for row in rows)
    assert all("reviewer_id" not in row and "human_decision" not in row for row in rows)


def test_machine_screening_rejects_scene_clusters_shared_across_splits(tmp_path: Path) -> None:
    source = tmp_path / "candidates.jsonl"
    output = tmp_path / "selected.jsonl"
    _write_manifest(source)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    rows[0]["scene_cluster"] = rows[-1]["scene_cluster"]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="scene clusters cross proposed splits"):
        select_machine_screened_manifest(
            source,
            output,
            targets={"train": 2, "val": 1, "test": 1},
            agent_id="lane-screen-v1",
        )
