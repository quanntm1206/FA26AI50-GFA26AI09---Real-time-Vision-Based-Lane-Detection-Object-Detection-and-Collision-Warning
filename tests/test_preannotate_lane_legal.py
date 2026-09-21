import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from scripts.preannotate_lane_legal import build_cvat_preannotations


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _approved_candidate() -> dict:
    return {
        "image_id": "lane-1",
        "image_path": "images/train/source.jpg",
        "width": 960,
        "height": 540,
        "split": "train",
        "screening_status": "approved",
    }


def test_preannotations_are_pending_and_contain_no_invented_legal_semantics(tmp_path: Path) -> None:
    manifest = tmp_path / "approved.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    output = tmp_path / "annotations.xml"
    _write_jsonl(manifest, [_approved_candidate()])
    _write_jsonl(
        predictions,
        [{"image_id": "lane-1", "lanes": [{"points_px": [[100, 500], [130, 300], [150, 180]], "confidence": 0.91}]}],
    )

    report = build_cvat_preannotations(predictions, manifest, output, model_id="clrnet-local")

    assert report == {"images": 1, "lanes": 1, "model_id": "clrnet-local", "review_status": "pending"}
    root = ET.parse(output).getroot()
    assert root.findtext("meta/task/mode") == "annotation"
    assert root.findtext("meta/task/labels/label/name") == "lane_marking"
    image = root.find("image")
    assert image is not None
    assert image.attrib["name"] == "lane-1.jpg"
    polyline = image.find("polyline")
    assert polyline is not None
    attributes = {node.attrib["name"]: node.text for node in polyline.findall("attribute")}
    assert attributes["color"] == "unknown"
    assert attributes["style"] == "unknown"
    assert attributes["multiplicity"] == "unknown"
    assert attributes["ego_relation"] == "other"
    assert attributes["ego_side"] == "false"
    assert attributes["direction_role"] == "unknown"
    assert attributes["review_status"] == "pending"


def test_preannotations_require_human_screening_approval(tmp_path: Path) -> None:
    candidate = _approved_candidate()
    candidate["screening_status"] = "pending"
    manifest = tmp_path / "pending.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(manifest, [candidate])
    _write_jsonl(predictions, [{"image_id": "lane-1", "lanes": []}])

    with pytest.raises(ValueError, match="human-approved"):
        build_cvat_preannotations(predictions, manifest, tmp_path / "out.xml", model_id="model")


def test_preannotations_reject_out_of_bounds_points(tmp_path: Path) -> None:
    manifest = tmp_path / "approved.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(manifest, [_approved_candidate()])
    _write_jsonl(predictions, [{"image_id": "lane-1", "lanes": [{"points_px": [[100, 500], [961, 100]]}]}])

    with pytest.raises(ValueError, match="outside image bounds"):
        build_cvat_preannotations(predictions, manifest, tmp_path / "out.xml", model_id="model")
