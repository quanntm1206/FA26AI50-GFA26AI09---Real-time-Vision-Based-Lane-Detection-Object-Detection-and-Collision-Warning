import json
import subprocess
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from scripts.prepare_lane_legal_candidates_v2 import _assign_scene_clusters, prepare_lane_legal_candidate_pool


ROOT = Path(__file__).resolve().parents[1]


def _road(path: Path, group: int, frame: int) -> None:
    image = Image.new("RGB", (320, 180), (40 + group * 15, 110 + frame, 160))
    draw = ImageDraw.Draw(image)
    # Give each synthetic scene a stable, high-contrast skyline signature so
    # global perceptual-hash grouping only merges frames from the same scene.
    palette = ((220, 40, 40), (40, 180, 40), (40, 80, 220), (220, 160, 30), (180, 40, 180), (20, 180, 180), (230, 90, 20), (90, 40, 210))
    base = palette[group % len(palette)]
    for column in range(8):
        bit = ((group * 73 + 19) >> (column % 7)) & 1
        color = base if bit else tuple(channel // 6 for channel in base)
        draw.rectangle((column * 40, 0, column * 40 + 39, 64), fill=color)
    draw.polygon(((50, 180), (130, 75), (190, 75), (280, 180)), fill=(65, 65, 65))
    draw.line((105, 180, 145, 80), fill="white", width=5)
    draw.line((215, 180, 175, 80), fill="yellow", width=5)
    draw.rectangle((10 + frame * 12, 20, 18 + frame * 12, 28), fill=(group * 20, frame * 70, 255))
    image.save(path)


def test_v2_pool_is_deterministic_scene_disjoint_and_screening_only(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for group in range(8):
        for frame in range(3):
            _road(source / f"{group * 100 + frame:04d}.jpg", group, frame)

    first = prepare_lane_legal_candidate_pool(
        source,
        tmp_path / "first",
        proposed_counts={"train": 12, "val": 6, "test": 6},
        seed=17,
        max_per_scene=3,
        max_dhash_distance=8,
    )
    second = prepare_lane_legal_candidate_pool(
        source,
        tmp_path / "second",
        proposed_counts={"train": 12, "val": 6, "test": 6},
        seed=17,
        max_per_scene=3,
        max_dhash_distance=8,
    )

    first_rows = [json.loads(line) for line in Path(first["manifest"]).read_text().splitlines()]
    second_rows = [json.loads(line) for line in Path(second["manifest"]).read_text().splitlines()]
    assert [(row["proposed_split"], row["source_member"]) for row in first_rows] == [
        (row["proposed_split"], row["source_member"]) for row in second_rows
    ]
    assert first["selected"] == 24
    assert first["proposed_counts"] == {"test": 6, "train": 12, "val": 6}
    assert Path(first["candidate_inventory"]).is_file()
    assert set(first["coverage_estimate"]) == {"white_candidates", "yellow_candidates", "thresholds"}
    assert first["coverage_estimate"]["thresholds"] == {"white_ratio": 0.01, "yellow_ratio": 0.01}
    inventory = [json.loads(line) for line in Path(first["candidate_inventory"]).read_text().splitlines()]
    assert len(inventory) == 24
    assert {row["selection_status"] for row in inventory} == {"selected"}
    assert all(row["rejection_reason"] is None for row in inventory)
    clusters_by_split = {split: set() for split in ("train", "val", "test")}
    for row in first_rows:
        clusters_by_split[row["proposed_split"]].add(row["scene_cluster"])
        assert row["screening_status"] == "pending"
        assert row["annotation_status"] == "pending"
        assert "lane_visibility_score" in row["selection"]
        assert set(row["selection"]["coverage_estimate"]) == {"white_ratio", "yellow_ratio"}
        assert (tmp_path / "first" / row["image_path"]).is_file()
    assert clusters_by_split["train"].isdisjoint(clusters_by_split["val"])
    assert clusters_by_split["train"].isdisjoint(clusters_by_split["test"])
    assert clusters_by_split["val"].isdisjoint(clusters_by_split["test"])


def test_optional_lane_predictions_only_prioritize_and_do_not_approve(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for group in range(2):
        for frame in range(2):
            _road(source / f"{group * 100 + frame:04d}.jpg", group, frame)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({"source_member": "0000.jpg", "lane_count": 2, "mean_confidence": 0.9}) + "\n",
        encoding="utf-8",
    )

    report = prepare_lane_legal_candidate_pool(
        source,
        tmp_path / "out",
        proposed_counts={"train": 2, "val": 2, "test": 0},
        seed=3,
        max_per_scene=2,
        max_dhash_distance=8,
        lane_predictions_path=predictions,
    )
    rows = [json.loads(line) for line in Path(report["manifest"]).read_text().splitlines()]
    predicted = next(row for row in rows if row["source_member"] == "0000.jpg")
    assert predicted["selection"]["model_lane_count"] == 2
    assert predicted["screening_status"] == "pending"


def test_inventory_explains_portrait_and_capacity_rejections(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for group in range(3):
        for frame in range(2):
            _road(source / f"{group * 100 + frame:04d}.jpg", group, frame)
    Image.new("RGB", (80, 160), "white").save(source / "portrait.jpg")

    report = prepare_lane_legal_candidate_pool(
        source,
        tmp_path / "out",
        proposed_counts={"train": 2, "val": 0, "test": 0},
        seed=5,
        max_per_scene=2,
        max_dhash_distance=8,
    )

    inventory = [json.loads(line) for line in Path(report["candidate_inventory"]).read_text().splitlines()]
    portrait = next(row for row in inventory if row["source_member"] == "portrait.jpg")
    assert portrait["selection_status"] == "rejected"
    assert portrait["rejection_reason"] == "PORTRAIT_OR_NON_LANDSCAPE"
    capacity_rejections = [row for row in inventory if row["rejection_reason"] == "NOT_SELECTED_CAPACITY"]
    assert len(capacity_rejections) == 4


def test_script_cli_can_run_from_repository_root() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/prepare_lane_legal_candidates_v2.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_scene_clustering_looks_across_short_sequence_gaps() -> None:
    items = [
        {"source_member": "images/0000.jpg", "dhash": 0},
        {"source_member": "images/0001.jpg", "dhash": (1 << 256) - 1},
        {"source_member": "images/0002.jpg", "dhash": 0},
    ]
    _assign_scene_clusters(items, max_numeric_gap=10, max_dhash_distance=1)
    assert items[0]["scene_cluster"] == items[2]["scene_cluster"]
    assert items[0]["scene_cluster"] != items[1]["scene_cluster"]


def test_scene_clustering_catches_near_duplicates_far_apart_in_source_order() -> None:
    items = [
        {"source_member": "images/0000.jpg", "dhash": 123},
        {"source_member": "images/0500.jpg", "dhash": (1 << 256) - 1},
        {"source_member": "images/1000.jpg", "dhash": 123},
    ]
    _assign_scene_clusters(items, max_numeric_gap=10, max_dhash_distance=1)
    assert items[0]["scene_cluster"] == items[2]["scene_cluster"]


def test_scene_clustering_uses_histogram_and_orb_for_distant_viewpoints() -> None:
    histogram = np.ones((24, 24), dtype=np.float32)
    descriptors = np.stack([np.full(32, value, dtype=np.uint8) for value in range(30)])
    items = [
        {"source_member": "images/0000.jpg", "dhash": 0, "_histogram": histogram, "_orb": descriptors},
        {
            "source_member": "images/1000.jpg",
            "dhash": (1 << 256) - 1,
            "_histogram": histogram.copy(),
            "_orb": descriptors.copy(),
        },
    ]

    _assign_scene_clusters(items, max_numeric_gap=10, max_dhash_distance=1)

    assert items[0]["scene_cluster"] == items[1]["scene_cluster"]
