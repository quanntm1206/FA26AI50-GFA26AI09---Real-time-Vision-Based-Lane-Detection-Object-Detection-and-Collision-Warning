"""Interactive, resumable CVAT pilot-then-eval import using a transient access token.

Run in the user's terminal. The token is read with getpass and never written to disk.
No existing annotations are replaced on a resumed or foreign task.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile

import requests


BASE = "http://localhost:8080"
IMPORT_FORMAT = "CVAT 1.1"
EXPORT_FORMAT = "CVAT for images 1.1"
BDD_CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle", "traffic light", "traffic sign")
PROJECT_NAME = "VN A73 drive 20261004"


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_subset(source_zip: Path, source_xml: Path, names: list[str],
                out_zip: Path, out_xml: Path) -> None:
    if len(names) != len(set(names)):
        raise ValueError("Duplicate pilot image names")
    names = sorted(names)  # Server uses lexicographical sorting; keep XML ids and ZIP order aligned.
    tree = ET.parse(source_xml)
    root = tree.getroot()
    images = {image.attrib["name"]: image for image in root.findall("image")}
    if any(name not in images for name in names):
        raise ValueError("Pilot image missing from XML")
    for image in root.findall("image"):
        root.remove(image)
    for index, name in enumerate(names):
        images[name].set("id", str(index))
        root.append(images[name])
    size = root.find("meta/task/size")
    if size is not None:
        size.text = str(len(names))
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source_zip) as source, ZipFile(out_zip, "w", ZIP_DEFLATED) as target:
        if any(name not in source.namelist() for name in names):
            raise ValueError("Pilot image missing from ZIP")
        for name in names:
            target.writestr(name, source.read(name))
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)


def _shapes(image: ET.Element) -> list[dict]:
    output = []
    for shape in image:
        if shape.tag not in ("polyline", "box"):
            continue
        coords = ([float(number) for pair in shape.attrib["points"].split(";")
                   for number in pair.split(",")] if shape.tag == "polyline" else
                  [float(shape.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")])
        attrs = {attr.attrib["name"]: (attr.text or "").strip().lower()
                 for attr in shape.findall("attribute")}
        output.append({"tag": shape.tag, "label": shape.attrib.get("label"),
                       "coords": coords, "attrs": attrs})
    return output


def compare_xml(expected: Path, actual: Path) -> dict:
    def load(path: Path) -> dict[str, ET.Element]:
        images = ET.parse(path).getroot().findall("image")
        result = {image.attrib["name"]: image for image in images}
        if len(result) != len(images):
            raise ValueError(f"Duplicate image name in {path}")
        return result

    before, after = load(expected), load(actual)
    errors = []
    if set(before) != set(after):
        errors.append(f"Image name set differs: before={len(before)} after={len(after)}")
    shape_count = Counter()
    for name in sorted(set(before) & set(after)):
        expected_shapes = _shapes(before[name])
        actual_shapes = _shapes(after[name])
        shape_count.update(shape["tag"] for shape in expected_shapes)
        if len(expected_shapes) != len(actual_shapes):
            errors.append(f"{name}: shape count {len(expected_shapes)} != {len(actual_shapes)}")
            continue
        remaining = actual_shapes[:]
        for shape in expected_shapes:
            candidates = [(max(abs(a - b) for a, b in zip(shape["coords"], candidate["coords"])), index)
                          for index, candidate in enumerate(remaining)
                          if shape["tag"] == candidate["tag"] and shape["label"] == candidate["label"]
                          and len(shape["coords"]) == len(candidate["coords"])
                          and all(candidate["attrs"].get(key) == value
                                  for key, value in shape["attrs"].items())]
            if not candidates:
                errors.append(f"{name}: missing shape/attribute {shape['tag']} {shape['label']}")
                continue
            delta, index = min(candidates)
            if delta > 0.5:
                errors.append(f"{name}: coordinate drift {delta:.3f}px")
            remaining.pop(index)
    return {"pass": not errors, "images": len(before), "shapes": dict(shape_count),
            "errors": errors[:20]}


def _labels() -> list[dict]:
    lane_attrs = [{"name": name, "mutable": True, "input_type": "text",
                   "default_value": "unknown", "values": []}
                  for name in ("side", "type", "multiplicity", "color", "detector", "reviewed")]
    box_attrs = [{"name": "reviewed", "mutable": True, "input_type": "text",
                  "default_value": "false", "values": []}]
    return [{"name": "lane_marking", "type": "polyline", "attributes": lane_attrs},
            *({"name": name, "type": "rectangle", "attributes": box_attrs}
              for name in BDD_CLASSES)]


class CVAT:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}"})
        self._request("GET", "/api/users/self")

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        response = self.session.request(method, BASE + path, timeout=(10, 600), **kwargs)
        if response.status_code >= 400:
            raise RuntimeError(f"CVAT {method} {path}: HTTP {response.status_code}: {response.text[:500]}")
        return response

    def json(self, method: str, path: str, **kwargs) -> dict:
        return self._request(method, path, **kwargs).json()

    def poll(self, rq_id: str, timeout_s: int = 900) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            request = self.json("GET", f"/api/requests/{rq_id}")
            if request["status"] == "finished":
                return request
            if request["status"] == "failed":
                raise RuntimeError(f"CVAT request {rq_id} failed: {request.get('message', '')}")
            time.sleep(3)
        raise TimeoutError(f"CVAT request {rq_id} timed out")

    def project(self, report: dict) -> int:
        if report.get("project_id"):
            project = self.json("GET", f"/api/projects/{report['project_id']}")
            if project.get("name") != PROJECT_NAME:
                raise RuntimeError("Saved project ID points to another project")
            return project["id"]
        page = 1
        matches = []
        while True:
            listing = self.json("GET", "/api/projects", params={"page": page, "page_size": 100})
            matches.extend(item for item in listing.get("results", []) if item["name"] == PROJECT_NAME)
            if page * 100 >= listing.get("count", 0):
                break
            page += 1
        if len(matches) > 1:
            raise RuntimeError("Multiple projects have the chosen name")
        if matches:
            project = self.json("GET", f"/api/projects/{matches[0]['id']}")
            labels = {item["name"] for item in project.get("labels", [])}
            if labels != {item["name"] for item in _labels()}:
                raise RuntimeError("Existing VN project label set differs; refusing to reuse")
            return project["id"]
        return self.json("POST", "/api/projects", json={"name": PROJECT_NAME, "labels": _labels()})["id"]

    def create_task(self, name: str, project_id: int, segment_size: int) -> int:
        return self.json("POST", "/api/tasks", json={"name": name, "project_id": project_id,
                                                       "segment_size": segment_size})["id"]

    def upload_images(self, task_id: int, archive: Path, expected: int) -> None:
        with archive.open("rb") as stream:
            response = self.json("POST", f"/api/tasks/{task_id}/data/",
                                 data={"image_quality": "80", "sorting_method": "lexicographical"},
                                 files={"client_files[0]": (archive.name, stream, "application/zip")})
        if response.get("rq_id"):
            self.poll(response["rq_id"])
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            meta = self.json("GET", f"/api/tasks/{task_id}/data/meta")
            if meta.get("size") == expected:
                return
            time.sleep(3)
        raise TimeoutError(f"Task {task_id} data did not reach {expected} images")

    def import_xml(self, task_id: int, xml: Path) -> None:
        with xml.open("rb") as stream:
            response = self.json("POST", f"/api/tasks/{task_id}/annotations/",
                                 params={"format": IMPORT_FORMAT, "location": "local", "import_mode": "replace"},
                                 files={"annotation_file": (xml.name, stream, "application/xml")})
        if response.get("rq_id"):
            self.poll(response["rq_id"])

    def export_xml(self, task_id: int, dest_zip: Path, dest_xml: Path) -> None:
        response = self.json("POST", f"/api/tasks/{task_id}/dataset/export",
                             params={"format": EXPORT_FORMAT, "save_images": "false", "location": "local"})
        if not response.get("rq_id"):
            raise RuntimeError("CVAT export did not return rq_id")
        request = self.poll(response["rq_id"])
        result_url = request.get("result_url")
        if not result_url:
            raise RuntimeError("CVAT export finished without result_url")
        parsed = urlparse(result_url)
        if parsed.hostname not in ("localhost", "127.0.0.1"):
            raise RuntimeError("CVAT export URL is not localhost")
        with self.session.get(result_url, stream=True, timeout=(10, 600)) as download:
            download.raise_for_status()
            with dest_zip.open("wb") as stream:
                for chunk in download.iter_content(1 << 20):
                    stream.write(chunk)
        with ZipFile(dest_zip) as archive:
            candidates = [name for name in archive.namelist() if name.endswith("annotations.xml")]
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one annotations.xml in CVAT export, got {candidates}")
            dest_xml.write_bytes(archive.read(candidates[0]))


def _save(report: dict, path: Path) -> None:
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(artifacts: Path, token: str) -> dict:
    folder = artifacts / "cvat_v1"
    report_path = folder / "import_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    rows = [row for row in _csv(artifacts / "eval_split.csv") if row["split"] == "eval"]
    mapping = {row["frame_file"]: row["cvat_name"] for row in _csv(folder / "cvat_frame_map.csv")}
    if len(rows) != 597 or len(mapping) < 597 or any(row["frame_file"] not in mapping for row in rows):
        raise ValueError("Frozen eval split/mapping does not contain 597 frames")
    by_light = {light: [row for row in rows if row["lighting"] == light]
                for light in ("day", "night", "dusk")}
    if any(len(group) < 10 for group in by_light.values()):
        raise ValueError("Need at least 10 frames per lighting group for pilot")
    pilot = [group[min(len(group) - 1, int((index + 0.5) * len(group) / 10))]
             for group in by_light.values() for index in range(10)]
    pilot_names = [mapping[row["frame_file"]] for row in pilot]
    source_zip = folder / "cvat_eval_images.zip"
    source_xml = folder / "cvat_eval_annotations.xml"
    pilot_zip, pilot_xml = folder / "pilot_30_images.zip", folder / "pilot_30_annotations.xml"
    if not pilot_zip.exists() or not pilot_xml.exists():
        make_subset(source_zip, source_xml, pilot_names, pilot_zip, pilot_xml)
    cvat = CVAT(token)
    report["project_id"] = cvat.project(report)
    report["project_name"] = PROJECT_NAME
    _save(report, report_path)
    for stage, count, archive, xml, segment in (("pilot", 30, pilot_zip, pilot_xml, 30),
                                                ("eval", 597, source_zip, source_xml, 100)):
        if stage == "eval" and not report.get("pilot", {}).get("roundtrip_pass"):
            raise RuntimeError("Pilot round-trip has not passed; refusing full eval import")
        state = report.setdefault(stage, {})
        name = f"VN A73 {stage} {count} pseudo unreviewed"
        if not state.get("task_id"):
            state["task_id"] = cvat.create_task(name, report["project_id"], segment)
            state["task_name"] = name
            _save(report, report_path)
        task = cvat.json("GET", f"/api/tasks/{state['task_id']}")
        if task.get("name") != name or task.get("project_id") != report["project_id"]:
            raise RuntimeError("Saved task ID does not match expected project/name")
        if not state.get("images_uploaded"):
            if task.get("size", 0) not in (0, count):
                raise RuntimeError("Existing task has unexpected image count; refusing upload")
            if task.get("size", 0) == 0:
                cvat.upload_images(state["task_id"], archive, count)
            state["images_uploaded"] = count
            _save(report, report_path)
        if not state.get("pseudo_imported"):
            annotations = cvat.json("GET", f"/api/tasks/{state['task_id']}/annotations/")
            if annotations.get("shapes") or annotations.get("tracks"):
                raise RuntimeError("Task already has annotations; refusing replace without review")
            cvat.import_xml(state["task_id"], xml)
            state["pseudo_imported"] = True
            _save(report, report_path)
        export_zip = folder / f"{stage}_roundtrip.zip"
        export_xml = folder / f"{stage}_roundtrip.xml"
        cvat.export_xml(state["task_id"], export_zip, export_xml)
        check = compare_xml(xml, export_xml)
        state.update({"roundtrip_pass": check["pass"], "roundtrip": check,
                      "export_xml_sha256": _sha(export_xml), "image_count": count})
        _save(report, report_path)
        if not check["pass"]:
            raise RuntimeError(f"{stage} round-trip failed: {check['errors'][:3]}")
    report["status"] = "imported_pseudo_unreviewed"
    _save(report, report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    token = getpass.getpass("CVAT access token (hidden, not saved): ").strip()
    if not token:
        raise ValueError("Empty CVAT token")
    result = run(args.artifacts, token)
    print(json.dumps({"status": result["status"], "project_id": result["project_id"],
                      "pilot_task_id": result["pilot"]["task_id"],
                      "eval_task_id": result["eval"]["task_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
