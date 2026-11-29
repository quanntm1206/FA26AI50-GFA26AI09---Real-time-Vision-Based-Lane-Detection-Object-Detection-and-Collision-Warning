"""Merge A73 objects_v2 boxes into CVAT for images 1.1 XML (v2), preserving polylines."""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

TASK_BOX_LABELS = {
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
}
TASK_LABELS = TASK_BOX_LABELS | {"lane_marking"}


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def load_frame_map(path: Path) -> dict[str, str]:
    """cvat_name -> frame_file"""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["cvat_name"]: r["frame_file"] for r in rows}


def load_objects(path: Path) -> dict[str, dict]:
    by_ff: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_ff[rec["frame_file"]] = rec
    return by_ff


def _polyline_sig(el: ET.Element) -> tuple:
    attrs = tuple(sorted((k, el.attrib[k]) for k in el.attrib))
    children = tuple(
        (c.tag, tuple(sorted(c.attrib.items())), (c.text or "").strip())
        for c in list(el)
    )
    return (el.tag, attrs, children)


def parse_images(root: ET.Element) -> list[ET.Element]:
    return [el for el in list(root) if el.tag == "image"]


def check_cvat_v2(v1_xml: Path | str, v2_xml: Path | str) -> dict:
    """Parse both XMLs; raise AssertionError on failures. Returns a check report dict."""
    t1 = ET.parse(str(v1_xml))
    t2 = ET.parse(str(v2_xml))
    r1, r2 = t1.getroot(), t2.getroot()
    imgs1, imgs2 = parse_images(r1), parse_images(r2)
    assert len(imgs1) == len(imgs2), f"image count {len(imgs1)} != {len(imgs2)}"
    for a, b in zip(imgs1, imgs2):
        for key in ("id", "name", "width", "height"):
            assert a.attrib.get(key) == b.attrib.get(key), (key, a.attrib, b.attrib)
        poly1 = [_polyline_sig(c) for c in list(a) if c.tag != "box"]
        poly2 = [_polyline_sig(c) for c in list(b) if c.tag != "box"]
        assert poly1 == poly2, f"polylines differ for image {a.attrib.get('name')}"
        w, h = int(b.attrib["width"]), int(b.attrib["height"])
        for box in b.findall("box"):
            label = box.attrib.get("label", "")
            assert label in TASK_BOX_LABELS, f"unknown box label {label!r}"
            xtl, ytl = float(box.attrib["xtl"]), float(box.attrib["ytl"])
            xbr, ybr = float(box.attrib["xbr"]), float(box.attrib["ybr"])
            assert 0.0 <= xtl <= xbr <= float(w) + 1e-6, (xtl, xbr, w)
            assert 0.0 <= ytl <= ybr <= float(h) + 1e-6, (ytl, ybr, h)
    return {"ok": True, "n_images": len(imgs2),
            "n_boxes": sum(len(i.findall("box")) for i in imgs2),
            "n_non_box": sum(len([c for c in list(i) if c.tag != "box"]) for i in imgs2)}


def _make_box(label: str, xyxy: list[float]) -> ET.Element:
    xtl, ytl, xbr, ybr = (round(float(v), 2) for v in xyxy)
    el = ET.Element(
        "box",
        {
            "label": label,
            "source": "auto",
            "occluded": "0",
            "xtl": f"{xtl:.2f}",
            "ytl": f"{ytl:.2f}",
            "xbr": f"{xbr:.2f}",
            "ybr": f"{ybr:.2f}",
            "z_order": "0",
        },
    )
    attr = ET.SubElement(el, "attribute", {"name": "reviewed"})
    attr.text = "false"
    return el


def build_cvat_v2(v1_xml: Path, frame_map: Path, objects_jsonl: Path, out_xml: Path) -> dict:
    out_xml = Path(out_xml)
    refuse_overwrite(out_xml)
    check_path = out_xml.parent / "xml_check.json"
    readme_path = out_xml.parent / "README.md"
    refuse_overwrite(check_path)
    refuse_overwrite(readme_path)

    name_to_ff = load_frame_map(frame_map)
    objects = load_objects(objects_jsonl)
    tree = ET.parse(str(v1_xml))
    root = tree.getroot()

    for image in parse_images(root):
        kept = [c for c in list(image) if c.tag != "box"]
        for c in list(image):
            image.remove(c)
        for c in kept:
            image.append(c)
        ff = name_to_ff.get(image.attrib["name"])
        rec = objects.get(ff or "", {})
        for b in rec.get("boxes", []):
            label = b["label"]
            if label not in TASK_BOX_LABELS:
                raise SystemExit(f"box label not in task set: {label!r}")
            image.append(_make_box(label, b["xyxy"]))

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    partial = out_xml.with_name(out_xml.name + ".partial")
    tree.write(str(partial), encoding="utf-8", xml_declaration=True)
    # ElementTree may use CRLF on Windows; normalize to LF
    raw = partial.read_bytes().replace(bytes([13, 10]), bytes([10]))
    if not raw.endswith(bytes([10])):
        raw = raw + bytes([10])
    partial.write_bytes(raw)
    partial.replace(out_xml)

    report = check_cvat_v2(v1_xml, out_xml)
    check_path.write_text(json.dumps(report, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    readme_lines = [
        "# CVAT annotations v2 (A73)",
        "",
        "Import in CVAT UI (no API / token):",
        "",
        "1. Open task 2.",
        "2. Actions -> Upload annotations.",
        "3. Choose format **CVAT 1.1**.",
        "4. Upload `cvat_eval_annotations_v2.xml`.",
        "",
    ]
    readme_path.write_text(chr(10).join(readme_lines), encoding="utf-8", newline=chr(10))
    return {"out": str(out_xml), "check": str(check_path), "readme": str(readme_path), **report}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1-xml", type=Path, required=True)
    ap.add_argument("--frame-map", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build_cvat_v2(a.v1_xml, a.frame_map, a.objects, a.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

