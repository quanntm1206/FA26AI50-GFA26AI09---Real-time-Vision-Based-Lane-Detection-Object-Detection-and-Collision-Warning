import json
from pathlib import Path

from scripts.validate_lane_machine_provisional import validate_machine_provisional_release


def test_provisional_release_is_distinct_from_human_verified_release(tmp_path: Path) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    manifest = tmp_path / "manifest.jsonl"
    rows = []
    for split in ("train", "val", "test"):
        rows.append(
            {
                "image_id": split,
                "image_path": "image.jpg",
                "proposed_split": split,
                "scene_cluster": f"cluster-{split}",
                "width": 100,
                "height": 50,
                "screening_status": "machine_approved",
                "annotation_status": "machine_provisional",
                "machine_screening": {"agent_id": "screen", "human_verified": False},
                "machine_annotation": {
                    "human_verified": False,
                    "primary_model": {"model_id": "primary", "repository_revision": "a", "checkpoint_sha256": "1" * 64},
                    "review_model": {"model_id": "review", "repository_revision": "b", "checkpoint_sha256": "2" * 64},
                    "geometry_sources": [],
                    "quality_tier": "unresolved",
                    "training_eligible": False,
                },
                "markings": [],
                "boundary_groups": [],
            }
        )
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    receipt = validate_machine_provisional_release(
        manifest,
        data_root=tmp_path,
        expected_counts={"train": 1, "val": 1, "test": 1},
    )

    assert receipt["pass"] is True
    assert receipt["release_class"] == "machine-reviewed/provisional"
    assert receipt["human_verified"] is False
