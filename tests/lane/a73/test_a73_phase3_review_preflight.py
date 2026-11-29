import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/lane"))
SPEC = importlib.util.spec_from_file_location(
    "a73_phase3_review_preflight",
    Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase3_review_preflight.py",
)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


def _xml(names, *, label="car", reviewed="true", box="1,2,30,40"):
    xtl, ytl, xbr, ybr = box.split(",")
    images = "".join(
        f'<image id="{i}" name="{name}" width="100" height="80">'
        f'<box label="{label}" xtl="{xtl}" ytl="{ytl}" xbr="{xbr}" ybr="{ybr}">'
        f'<attribute name="reviewed">{reviewed}</attribute></box></image>'
        for i, name in enumerate(names)
    )
    return f"<annotations><version>1.1</version>{images}</annotations>"


@pytest.fixture
def review_files(tmp_path):
    cvat = tmp_path / "cvat_v1"
    cvat.mkdir()
    (tmp_path / "eval_split.csv").write_text(
        "split,frame_file\neval,session/one.jpg\neval,session/two.jpg\n", encoding="utf-8"
    )
    (cvat / "cvat_frame_map.csv").write_text(
        "cvat_name,frame_file\n000_one.jpg,session/one.jpg\n001_two.jpg,session/two.jpg\n",
        encoding="utf-8",
    )
    baseline = cvat / "eval_roundtrip.xml"
    baseline.write_text(_xml(["000_one.jpg", "001_two.jpg"], reviewed="false"), encoding="utf-8")
    (cvat / "import_report.json").write_text(json.dumps({
        "project_id": 1, "eval": {"task_id": 2, "roundtrip_pass": True,
        "export_xml_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}
    }), encoding="utf-8")
    export = tmp_path / "human.xml"
    export.write_text(_xml(["000_one.jpg", "001_two.jpg"]), encoding="utf-8")
    manifest = tmp_path / "review.json"
    _sign(manifest, export)
    return tmp_path, export, manifest


def _sign(manifest, export):
    manifest.write_text(json.dumps({
        "schema": "a73-human-review-v1", "task_id": 2, "status": "human_reviewed",
        "reviewed_by": "reviewer", "reviewed_frames": 2,
        "annotation_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
    }), encoding="utf-8")


def test_valid_review_export_passes(review_files):
    artifacts, export, manifest = review_files
    report = preflight.validate_export(artifacts, export, manifest, expected_count=2)
    assert report["status"] == "ready_for_eval"
    assert report["images"] == 2 and report["boxes"] == 2


@pytest.mark.parametrize("mutate,match", [
    (lambda text: text.replace("001_two.jpg", "000_one.jpg"), "Duplicate"),
    (lambda text: text.replace("001_two.jpg", "other.jpg"), "image names"),
    (lambda text: text.replace('label="car"', 'label="unknown"'), "Unknown label"),
    (lambda text: text.replace("<attribute name=\"reviewed\">true", "<attribute name=\"reviewed\">false", 1), "not reviewed"),
    (lambda text: text.replace('xbr="30"', 'xbr="101"'), "bounds"),
])
def test_bad_export_rejected(review_files, mutate, match):
    artifacts, export, manifest = review_files
    export.write_text(mutate(export.read_text(encoding="utf-8")), encoding="utf-8")
    _sign(manifest, export)
    with pytest.raises(ValueError, match=match):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)


def test_pseudo_hash_and_bad_attestation_rejected(review_files):
    artifacts, export, manifest = review_files
    export.write_bytes((artifacts / "cvat_v1/eval_roundtrip.xml").read_bytes())
    _sign(manifest, export)
    with pytest.raises(ValueError, match="unchanged pseudo"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)
    export.write_text(_xml(["000_one.jpg", "001_two.jpg"]), encoding="utf-8")
    draft = json.loads(manifest.read_text(encoding="utf-8"))
    draft["status"] = "draft"
    manifest.write_text(json.dumps(draft), encoding="utf-8")
    with pytest.raises(ValueError, match="human_reviewed"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)


def test_bad_hash_and_missing_image_rejected(review_files):
    artifacts, export, manifest = review_files
    m = json.loads(manifest.read_text(encoding="utf-8"))
    m["annotation_sha256"] = "0" * 64
    manifest.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)
    export.write_text(_xml(["000_one.jpg"]), encoding="utf-8")
    _sign(manifest, export)
    with pytest.raises(ValueError, match="image names"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)


def test_invalid_lane_attribute_and_changed_dimensions_rejected(review_files):
    artifacts, export, manifest = review_files
    lane = ('<polyline label="lane_marking" points="1,2;30,40">'
            '<attribute name="reviewed">true</attribute>'
            '<attribute name="side">left</attribute>'
            '<attribute name="type">invented</attribute>'
            '<attribute name="multiplicity">single</attribute>'
            '<attribute name="color">white</attribute></polyline>')
    export.write_text(export.read_text(encoding="utf-8").replace("</image>", lane + "</image>", 1),
                      encoding="utf-8")
    _sign(manifest, export)
    with pytest.raises(ValueError, match="Invalid lane attribute"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)
    export.write_text(_xml(["000_one.jpg", "001_two.jpg"]).replace('width="100"', 'width="101"', 1),
                      encoding="utf-8")
    _sign(manifest, export)
    with pytest.raises(ValueError, match="dimensions changed"):
        preflight.validate_export(artifacts, export, manifest, expected_count=2)
