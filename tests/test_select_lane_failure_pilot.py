import json
from pathlib import Path

from scripts.select_lane_failure_pilot import select_failure_pilot, write_failure_pilot


def _row(index: int, tier: str, split: str, cluster: str) -> dict:
    return {
        "image_id": f"image-{index:03d}",
        "image_path": f"images/{split}/image-{index:03d}.jpg",
        "split": split,
        "proposed_split": split,
        "scene_cluster": cluster,
        "machine_annotation": {"quality_tier": tier, "human_verified": False},
    }


def test_failure_pilot_excludes_test_and_balances_tiers_and_clusters() -> None:
    rows = []
    for index in range(30):
        rows.append(_row(index, "unresolved", "train" if index % 2 else "val", f"u-{index % 8}"))
    for index in range(30, 90):
        rows.append(_row(index, "low", "train" if index % 3 else "val", f"l-{index % 12}"))
    rows.append(_row(999, "unresolved", "test", "sealed"))
    rows.append(_row(998, "high", "train", "high"))

    selected = select_failure_pilot(rows, limit=50)

    assert len(selected) == 50
    assert all(row["split"] != "test" for row in selected)
    assert {row["machine_annotation"]["quality_tier"] for row in selected} == {"low", "unresolved"}
    assert sum(row["machine_annotation"]["quality_tier"] == "unresolved" for row in selected) == 20
    assert len({row["scene_cluster"] for row in selected}) >= 16


def test_failure_pilot_is_deterministic() -> None:
    rows = [_row(index, "low", "train", f"c-{index % 4}") for index in range(20)]

    first = select_failure_pilot(rows, limit=12)
    second = select_failure_pilot(list(reversed(rows)), limit=12)

    assert [row["image_id"] for row in first] == [row["image_id"] for row in second]


def test_write_failure_pilot_records_provenance(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    rows = [_row(index, "low", "train", f"c-{index % 3}") for index in range(5)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "pilot.jsonl"
    report = tmp_path / "report.json"

    result = write_failure_pilot(source, output_path=output, report_path=report, limit=4)

    assert result["selected"] == 4
    assert result["sealed_test_images"] == 0
    assert len(result["source_manifest_sha256"]) == 64
    assert len(output.read_text(encoding="utf-8").splitlines()) == 4
