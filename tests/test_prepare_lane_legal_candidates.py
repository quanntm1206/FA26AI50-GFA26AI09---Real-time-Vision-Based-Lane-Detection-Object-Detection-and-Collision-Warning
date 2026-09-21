import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.prepare_lane_legal_candidates import prepare_lane_legal_candidates


def _make_road_image(path: Path, index: int) -> None:
    image = Image.new("RGB", (320, 180), (40 + index * 12, 120, 180))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 80, 320, 180), fill=(70, 70, 70))
    draw.line((120 + index % 3, 180, 155, 85), fill="white", width=4)
    draw.line((200 - index % 3, 180, 165, 85), fill="yellow", width=4)
    image.save(path)


def test_selection_is_deterministic_counted_and_group_disjoint(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for index in range(12):
        _make_road_image(source / f"{index:04d}.jpg", index)

    first = prepare_lane_legal_candidates(
        source,
        tmp_path / "first",
        counts={"train": 4, "val": 2, "test": 2},
        seed=42,
        group_size=2,
        max_per_group=2,
    )
    second = prepare_lane_legal_candidates(
        source,
        tmp_path / "second",
        counts={"train": 4, "val": 2, "test": 2},
        seed=42,
        group_size=2,
        max_per_group=2,
    )

    first_rows = [json.loads(line) for line in Path(first["manifest"]).read_text().splitlines()]
    second_rows = [json.loads(line) for line in Path(second["manifest"]).read_text().splitlines()]
    assert [(row["split"], row["source_member"]) for row in first_rows] == [
        (row["split"], row["source_member"]) for row in second_rows
    ]
    assert first["selected_by_split"] == {"test": 2, "train": 4, "val": 2}

    groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in first_rows:
        groups_by_split[row["split"]].add(row["provenance"]["location_group"])
        assert row["annotation_status"] == "pending"
        assert (tmp_path / "first" / row["image_path"]).is_file()
    assert groups_by_split["train"].isdisjoint(groups_by_split["val"])
    assert groups_by_split["train"].isdisjoint(groups_by_split["test"])
    assert groups_by_split["val"].isdisjoint(groups_by_split["test"])
