"""Build CVAT 1.1 image-task import artifacts from unreviewed pseudo JSONL.

Format follows CVAT's own exporter/parser at
https://github.com/cvat-ai/cvat/blob/develop/cvat/apps/dataset_manager/formats/cvat.py
No CVAT server call is made here; import must still be validated in a live task.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BDD_CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle",
               "bicycle", "traffic light", "traffic sign")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_pseudo(path: Path) -> dict[str, dict]:
    data = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["status"] == "pseudo":
                data[row["frame_file"]] = row
    return data


def flat_name(index: int, row: dict[str, str]) -> str:
    base = f"{index:05d}_{row['source']}_{row['session']}_{Path(row['frame_file']).stem}.jpg"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", base)


def add_attr(parent: ET.Element, name: str, value: str) -> None:
    ET.SubElement(parent, "attribute", name=name).text = value


def xml_root(name: str, size: int) -> ET.Element:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(task, "name").text = name
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "size").text = str(size)
    labels = ET.SubElement(task, "labels")
    for name in ("lane_marking", *BDD_CLASSES):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        attrs = ET.SubElement(label, "attributes")
        if name == "lane_marking":
            for key in ("side", "type", "multiplicity", "color", "detector", "reviewed"):
                attr = ET.SubElement(attrs, "attribute")
                ET.SubElement(attr, "name").text = key
                ET.SubElement(attr, "mutable").text = "True"
                ET.SubElement(attr, "input_type").text = "text"
                ET.SubElement(attr, "default_value").text = "unknown"
        else:
            attr = ET.SubElement(attrs, "attribute")
            ET.SubElement(attr, "name").text = "reviewed"
            ET.SubElement(attr, "mutable").text = "True"
            ET.SubElement(attr, "input_type").text = "text"
            ET.SubElement(attr, "default_value").text = "false"
    return root


def nearest_ego_indices(lanes: list[dict], width: int) -> dict[str, int]:
    bottom = []
    for i, lane in enumerate(lanes):
        if len(lane["points"]) < 2:
            continue
        x, _ = max(lane["points"], key=lambda p: p[1])
        bottom.append((i, x))
    left = [(i, x) for i, x in bottom if x < width / 2]
    right = [(i, x) for i, x in bottom if x >= width / 2]
    result = {}
    if left:
        result["left"] = max(left, key=lambda p: p[1])[0]
    if right:
        result["right"] = min(right, key=lambda p: p[1])[0]
    return result


def add_image(root: ET.Element, image_id: int, name: str, lane: dict, objects: dict | None) -> None:
    width, height = lane["image_width"], lane["image_height"]
    image = ET.SubElement(root, "image", id=str(image_id), name=name, width=str(width), height=str(height))
    ego = nearest_ego_indices(lane["clrnet"], width) if lane["ego_geometry"] else {}
    side_by_index = {index: side for side, index in ego.items()}
    for index, boundary in enumerate(lane["clrnet"]):
        points = boundary["points"]
        if len(points) < 2:
            continue
        side = side_by_index.get(index, "unknown")
        mark = lane["marking"].get(side, {})
        poly = ET.SubElement(image, "polyline", label="lane_marking", source="auto", occluded="0",
                             points=";".join(f"{x:.2f},{y:.2f}" for x, y in points), z_order="0")
        for key, value in (("side", side), ("type", mark.get("type")),
                           ("multiplicity", mark.get("multiplicity")), ("color", mark.get("color")),
                           ("detector", "CLRNet-R18"), ("reviewed", "false")):
            add_attr(poly, key, str(value) if value is not None else "unknown")
    if objects:
        for box in objects["boxes"]:
            x1, y1, x2, y2 = box["xyxy"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                continue
            el = ET.SubElement(image, "box", label=box["label"], source="auto", occluded="0",
                               xtl=f"{x1:.2f}", ytl=f"{y1:.2f}", xbr=f"{x2:.2f}", ybr=f"{y2:.2f}", z_order="0")
            add_attr(el, "reviewed", "false")


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    queue = read_csv(args.queue)
    split = {r["frame_file"]: r["split"] for r in read_csv(args.split)}
    lanes, objects = read_pseudo(args.lanes), read_pseudo(args.objects)
    if len(queue) != len(split) or len(lanes) != len(queue) or len(objects) != len(queue):
        raise ValueError("Queue/split/pseudo counts differ; finish inference before export")
    all_xml = xml_root("VN A73 all pseudo — unreviewed", len(queue))
    eval_rows = [(i, row) for i, row in enumerate(queue) if split[row["frame_file"]] == "eval"]
    eval_xml = xml_root("VN A73 eval — review first", len(eval_rows))
    mappings = []
    eval_zip = args.out / "cvat_eval_images.zip"
    with ZipFile(eval_zip, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for i, row in enumerate(queue):
            relative = Path(row["frame_file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe frame path: {relative}")
            name = flat_name(i, row)
            role = split[row["frame_file"]]
            mappings.append({"cvat_name": name, "frame_file": row["frame_file"], "split": role,
                             "source": row["source"], "session": row["session"]})
            add_image(all_xml, i, name, lanes[row["frame_file"]], objects[row["frame_file"]])
            if role == "eval":
                add_image(eval_xml, len(eval_xml.findall("image")), name,
                          lanes[row["frame_file"]], objects[row["frame_file"]])
                source = args.images_root / relative
                if not source.is_file():
                    raise FileNotFoundError(source)
                archive.write(source, arcname=name)
    ET.ElementTree(all_xml).write(args.out / "cvat_all_annotations.xml", encoding="utf-8", xml_declaration=True)
    ET.ElementTree(eval_xml).write(args.out / "cvat_eval_annotations.xml", encoding="utf-8", xml_declaration=True)
    with (args.out / "cvat_frame_map.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mappings[0]))
        writer.writeheader()
        writer.writerows(mappings)
    return {"all_images": len(queue), "eval_images": len(eval_rows), "images_zip": str(eval_zip),
            "xml_format_reference": "https://github.com/cvat-ai/cvat/blob/develop/cvat/apps/dataset_manager/formats/cvat.py",
            "server_import_verified": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "split", "lanes", "objects", "images-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
