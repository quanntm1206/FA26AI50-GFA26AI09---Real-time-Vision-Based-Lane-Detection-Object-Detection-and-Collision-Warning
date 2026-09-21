import hashlib
import json
from pathlib import Path

from scripts.convert_cvat_lane_legal import convert_cvat_lane_legal


def test_cvat_converter_builds_physical_stripes_and_boundary_groups(tmp_path: Path) -> None:
    image = tmp_path / "images" / "train" / "lane-1.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image fixture")
    candidate = {
        "image_id": "lane-1",
        "image_path": "images/train/lane-1.jpg",
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "width": 960,
        "height": 540,
        "split": "train",
        "scene_cluster": "scene-1",
        "provenance": {"source_type": "real", "source_id": "source-1", "license_or_consent": "approved"},
        "annotation_status": "pending",
    }
    manifest = tmp_path / "candidates.jsonl"
    manifest.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    xml = tmp_path / "annotations.xml"
    xml.write_text(
        """<annotations><image id="0" name="lane-1.jpg" width="960" height="540">
        <polyline label="lane_marking" points="100,500;130,300;150,180" group_id="7" occluded="0">
          <attribute name="marking_id">m-left</attribute>
          <attribute name="color">yellow</attribute>
          <attribute name="style">dashed</attribute>
          <attribute name="multiplicity">double</attribute>
          <attribute name="ego_relation">left_boundary</attribute>
          <attribute name="ego_side">true</attribute>
          <attribute name="direction_role">opposite_direction_divider</attribute>
          <attribute name="review_status">approved</attribute>
        </polyline>
        <polyline label="lane_marking" points="110,500;140,300;160,180" group_id="7" occluded="0">
          <attribute name="marking_id">m-far</attribute>
          <attribute name="color">yellow</attribute>
          <attribute name="style">solid</attribute>
          <attribute name="multiplicity">double</attribute>
          <attribute name="ego_relation">left_boundary</attribute>
          <attribute name="ego_side">false</attribute>
          <attribute name="direction_role">opposite_direction_divider</attribute>
          <attribute name="review_status">approved</attribute>
        </polyline>
        </image></annotations>""",
        encoding="utf-8",
    )
    output = tmp_path / "canonical.jsonl"

    report = convert_cvat_lane_legal(xml, manifest, output)
    row = json.loads(output.read_text(encoding="utf-8"))

    assert report["images"] == 1
    assert report["markings"] == 2
    assert row["annotation_status"] == "approved"
    assert row["boundary_groups"][0]["ego_side_marking_id"] == "m-left"
    assert row["boundary_groups"][0]["multiplicity"] == "double"


def test_converter_fails_when_group_attributes_disagree(tmp_path: Path) -> None:
    image = tmp_path / "lane-1.jpg"
    image.write_bytes(b"fixture")
    manifest = tmp_path / "candidates.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "image_id": "lane-1",
                "image_path": "lane-1.jpg",
                "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "width": 960,
                "height": 540,
                "split": "train",
                "scene_cluster": "scene-1",
                "provenance": {"source_type": "real", "source_id": "source-1", "license_or_consent": "approved"},
                "annotation_status": "pending",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    xml = tmp_path / "annotations.xml"
    xml.write_text(
        """<annotations><image name="lane-1.jpg" width="960" height="540">
        <polyline label="lane_marking" points="1,5;2,3" group_id="1">
          <attribute name="marking_id">a</attribute><attribute name="color">white</attribute><attribute name="style">solid</attribute>
          <attribute name="multiplicity">double</attribute><attribute name="ego_relation">left_boundary</attribute>
          <attribute name="ego_side">true</attribute><attribute name="direction_role">same_direction_separator</attribute>
          <attribute name="review_status">approved</attribute>
        </polyline>
        <polyline label="lane_marking" points="2,5;3,3" group_id="1">
          <attribute name="marking_id">b</attribute><attribute name="color">white</attribute><attribute name="style">dashed</attribute>
          <attribute name="multiplicity">double</attribute><attribute name="ego_relation">right_boundary</attribute>
          <attribute name="ego_side">false</attribute><attribute name="direction_role">same_direction_separator</attribute>
          <attribute name="review_status">approved</attribute>
        </polyline></image></annotations>""",
        encoding="utf-8",
    )

    try:
        convert_cvat_lane_legal(xml, manifest, tmp_path / "out.jsonl")
    except ValueError as error:
        assert "inconsistent group attribute" in str(error)
    else:
        raise AssertionError("expected inconsistent group attributes to fail")
