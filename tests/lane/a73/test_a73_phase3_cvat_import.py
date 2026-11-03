import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import pytest


SPEC = importlib.util.spec_from_file_location(
    "a73_phase3_cvat_import", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase3_cvat_import.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_pilot_package_has_only_chosen_images_and_metadata(tmp_path):
    source_zip = tmp_path / "all.zip"
    with ZipFile(source_zip, "w") as archive:
        archive.writestr("a.jpg", b"a")
        archive.writestr("b.jpg", b"b")
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(root, "image", id="0", name="a.jpg", width="10", height="10")
    ET.SubElement(root, "image", id="1", name="b.jpg", width="10", height="10")
    source_xml = tmp_path / "all.xml"
    ET.ElementTree(root).write(source_xml, encoding="utf-8")
    out_zip, out_xml = tmp_path / "pilot.zip", tmp_path / "pilot.xml"
    mod.make_subset(source_zip, source_xml, ["b.jpg", "a.jpg"], out_zip, out_xml)
    with ZipFile(out_zip) as archive:
        assert archive.namelist() == ["a.jpg", "b.jpg"]
    assert [x.attrib["name"] for x in ET.parse(out_xml).getroot().findall("image")] == ["a.jpg", "b.jpg"]


def test_roundtrip_checks_coordinates_and_attributes(tmp_path):
    def write_xml(path, x, reviewed):
        root = ET.Element("annotations")
        ET.SubElement(root, "version").text = "1.1"
        image = ET.SubElement(root, "image", id="0", name="a.jpg", width="100", height="100")
        poly = ET.SubElement(image, "polyline", label="lane_marking", points=f"{x},10;20,20")
        ET.SubElement(poly, "attribute", name="reviewed").text = reviewed
        ET.ElementTree(root).write(path, encoding="utf-8")
    expected, actual = tmp_path / "expected.xml", tmp_path / "actual.xml"
    write_xml(expected, 10, "false")
    write_xml(actual, 10.4, "false")
    assert mod.compare_xml(expected, actual)["pass"]
    write_xml(actual, 11, "false")
    assert not mod.compare_xml(expected, actual)["pass"]
    write_xml(actual, 10, "true")
    assert not mod.compare_xml(expected, actual)["pass"]


def test_upload_uses_indexed_client_files_field_required_by_cvat(tmp_path):
    archive = tmp_path / "pilot.zip"
    archive.write_bytes(b"test")
    cvat = object.__new__(mod.CVAT)
    sent = []

    def fake_json(method, path, **kwargs):
        if method == "POST":
            sent.append(kwargs)
            return {"rq_id": "request-1"}
        return {"size": 1}

    cvat.json = fake_json
    cvat.poll = lambda request_id: None
    cvat.upload_images(1, archive, 1)
    assert list(sent[0]["files"]) == ["client_files[0]"]


def test_annotation_import_uses_cvat_input_format_not_export_format(tmp_path):
    xml = tmp_path / "labels.xml"
    xml.write_text("<annotations/>")
    cvat = object.__new__(mod.CVAT)
    sent = []
    cvat.json = lambda method, path, **kwargs: sent.append(kwargs) or {"rq_id": "request-1"}
    cvat.poll = lambda request_id: None
    cvat.import_xml(1, xml)
    assert sent[0]["params"]["format"] == "CVAT 1.1"
