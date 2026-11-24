"""Evaluate a *human-reviewed* CVAT export; pseudo self-test is separate.

No accuracy is emitted without a review manifest bound to the exact XML hash.
Object mAP remains pending until a compatible evaluator/dependency is approved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


BDD_CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle", "traffic light", "traffic sign")
LANE_CANVAS = (1640, 590)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        return {row["frame_file"]: row for line in stream if (row := json.loads(line))}


def _lane_mask(lane: dict, width: int, height: int, canvas: tuple[int, int] = LANE_CANVAS, thickness: int = 30) -> np.ndarray:
    mask = np.zeros((canvas[1], canvas[0]), dtype=np.uint8)
    points = lane.get("points", [])
    if len(points) < 2 or width <= 0 or height <= 0:
        return mask
    scaled = np.array([[round(float(x) * canvas[0] / width),
                        round(float(y) * canvas[1] / height)] for x, y in points],
                      dtype=np.int32)
    cv2.polylines(mask, [scaled], False, 1, thickness)
    return mask


def lane_pair_counts(gt_lanes: list[dict], pred_lanes: list[dict],
                     width: int, height: int, canvas: tuple[int, int] = LANE_CANVAS, thickness: int = 30) -> dict[str, int]:
    """CULane-style 30 px mask IoU, threshold 0.5, maximum 1:1 matching (canvas / thickness: amendment_56a owner eval draws 1920x1080, 35 px)."""
    gt_masks = [_lane_mask(lane, width, height, canvas, thickness) for lane in gt_lanes]
    pred_masks = [_lane_mask(lane, width, height, canvas, thickness) for lane in pred_lanes]
    adjacency = []
    for gt in gt_masks:
        candidates = []
        for index, pred in enumerate(pred_masks):
            intersection = np.count_nonzero(gt & pred)
            union = np.count_nonzero(gt | pred)
            if union and intersection / union >= 0.5:
                candidates.append((intersection / union, index))
        adjacency.append([index for _, index in sorted(candidates, reverse=True)])
    owner: dict[int, int] = {}

    def augment(gt_index: int, seen: set[int]) -> bool:
        for pred_index in adjacency[gt_index]:
            if pred_index in seen:
                continue
            seen.add(pred_index)
            if pred_index not in owner or augment(owner[pred_index], seen):
                owner[pred_index] = gt_index
                return True
        return False

    tp = sum(augment(index, set()) for index in range(len(gt_lanes)))
    return {"tp": tp, "fp": len(pred_lanes) - tp, "fn": len(gt_lanes) - tp}


def lane_f1(frames: list[dict]) -> float | None:
    tp = sum(int(row["tp"]) for row in frames)
    fp = sum(int(row["fp"]) for row in frames)
    fn = sum(int(row["fn"]) for row in frames)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None


def _known(value: object) -> bool:
    return value is not None and str(value).strip().lower() not in ("", "none", "unknown", "null")


def _style(value: object) -> object:
    return "broken" if str(value).lower() == "dashed" else value


def marking_frame_counts(gt: dict, pred: dict) -> dict[str, int]:
    valid = _known(gt.get("type"))
    covered = valid and _known(pred.get("type"))
    style = covered and _style(gt["type"]) == _style(pred["type"])
    multiplicity = covered and _known(gt.get("multiplicity")) and gt["multiplicity"] == pred.get("multiplicity")
    color = covered and _known(gt.get("color")) and gt["color"] == pred.get("color")
    return {"n": int(valid), "covered": int(covered),
            "joint_correct": int(style and multiplicity and color),
            "style_correct": int(style), "multiplicity_correct": int(multiplicity),
            "color_correct": int(color)}


def macro_f1(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    classes = {value for pair in pairs for value in pair}
    scores = []
    for label in classes:
        tp = sum(gt == label and pred == label for gt, pred in pairs)
        fp = sum(gt != label and pred == label for gt, pred in pairs)
        fn = sum(gt == label and pred != label for gt, pred in pairs)
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def validate_review_manifest(path: Path, xml: Path, expected_frames: int) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "human_reviewed":
        raise ValueError("Review manifest must have status=human_reviewed")
    if not str(manifest.get("reviewed_by", "")).strip():
        raise ValueError("Review manifest needs reviewed_by")
    if manifest.get("reviewed_frames") != expected_frames:
        raise ValueError("Review manifest reviewed_frames does not match eval")
    actual = hashlib.sha256(xml.read_bytes()).hexdigest()
    if manifest.get("annotation_sha256") != actual:
        raise ValueError("Review manifest SHA-256 does not match annotation XML")
    return manifest


def to_coco(gt: dict[str, dict], pred: dict[str, dict]) -> tuple[dict, list[dict]]:
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(BDD_CLASSES)]
    class_id = {c["name"]: c["id"] for c in categories}
    coco = {"info": {}, "licenses": [], "images": [], "annotations": [], "categories": categories}
    detections = []
    for image_id, name in enumerate(sorted(gt), start=1):
        item = gt[name]
        coco["images"].append({"id": image_id, "file_name": name,
                               "width": item["width"], "height": item["height"]})
        for box in item.get("boxes", []):
            x1, y1, x2, y2 = map(float, box["xyxy"])
            if box["label"] not in class_id or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid GT box: {box}")
            bbox = [x1, y1, x2 - x1, y2 - y1]
            coco["annotations"].append({"id": len(coco["annotations"]) + 1,
                                        "image_id": image_id, "category_id": class_id[box["label"]],
                                        "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0})
        for box in pred.get(name, {}).get("boxes", []):
            x1, y1, x2, y2 = map(float, box["xyxy"])
            if box["label"] not in class_id or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid detection box: {box}")
            detections.append({"image_id": image_id, "category_id": class_id[box["label"]],
                               "bbox": [x1, y1, x2 - x1, y2 - y1],
                               "score": float(box["confidence"])})
    return coco, detections


def block_bootstrap_ci(per_frame: list[dict], metric_fn, iterations: int = 2000,
                       seed: int = 20261004) -> dict:
    blocks: dict[str, list[dict]] = defaultdict(list)
    for row in per_frame:
        blocks[row["block_id"]].append(row)
    if not blocks:
        return {"n_blocks": 0, "low": None, "high": None}
    values = list(blocks.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        sample = [row for _ in values for row in rng.choice(values)]
        score = metric_fn(sample)
        if score is not None:
            samples.append(score)
    if not samples:
        return {"n_blocks": len(blocks), "low": None, "high": None}
    return {"n_blocks": len(blocks), "low": float(np.percentile(samples, 2.5)),
            "high": float(np.percentile(samples, 97.5))}


def parse_cvat(xml: Path) -> dict[str, dict]:
    root = ET.parse(xml).getroot()
    if root.tag != "annotations" or root.findtext("version") != "1.1":
        raise ValueError("Expected CVAT for images XML version 1.1")
    output = {}
    for image in root.findall("image"):
        name = image.attrib["name"]
        if name in output:
            raise ValueError(f"Duplicate CVAT image: {name}")
        row = {"width": int(image.attrib["width"]), "height": int(image.attrib["height"]),
               "lanes": [], "boxes": [], "marking": {}}
        for shape in image:
            if shape.tag == "polyline" and shape.attrib.get("label") == "lane_marking":
                attrs = {attr.attrib["name"]: attr.text for attr in shape.findall("attribute")}
                points = [[float(v) for v in pair.split(",")] for pair in shape.attrib["points"].split(";")]
                if len(points) >= 2:
                    row["lanes"].append({"points": points, "side": attrs.get("side")})
                    if attrs.get("side") in ("left", "right"):
                        row["marking"][attrs["side"]] = attrs
            elif shape.tag == "box":
                if shape.attrib.get("label") not in BDD_CLASSES:
                    raise ValueError(f"Unknown CVAT label: {shape.attrib.get('label')}")
                row["boxes"].append({"label": shape.attrib["label"],
                                     "xyxy": [float(shape.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")]})
        output[name] = row
    return output


def _nearest_sides(lanes: list[dict], width: int) -> dict[str, dict]:
    left, right = [], []
    for lane in lanes:
        points = lane.get("points", [])
        if len(points) < 2:
            continue
        x, _ = max(points, key=lambda point: point[1])
        (left if x < width / 2 else right).append((x, lane))
    out = {}
    if left:
        out["left"] = max(left, key=lambda pair: pair[0])[1]
    if right:
        out["right"] = min(right, key=lambda pair: pair[0])[1]
    return out


def _summary(frames: list[dict]) -> dict:
    score = lane_f1(frames)
    ego_total = sum(row.get("ego_total", 0) for row in frames)
    return {"frames": len(frames), "lane_f1": score,
            "lane_ci95_block": block_bootstrap_ci(frames, lane_f1) if score is not None else None,
            "ego_lane_detection_rate": sum(row.get("ego_hits", 0) for row in frames) / ego_total
            if ego_total else None, "ego_boundaries_scored": ego_total,
            "tp": sum(row["tp"] for row in frames),
            "fp": sum(row["fp"] for row in frames), "fn": sum(row["fn"] for row in frames)}


def _marking_summary(rows: list[dict]) -> dict:
    fields = ("n", "covered", "joint_correct", "style_correct", "multiplicity_correct",
              "color_correct", "joint_eligible", "multiplicity_eligible", "color_eligible")
    totals = {field: sum(row[field] for row in rows) for field in fields}
    def ratio(numerator: str, denominator: str) -> float | None:
        return totals[numerator] / totals[denominator] if totals[denominator] else None

    def joint_score(sample: list[dict]) -> float | None:
        eligible = sum(item["joint_eligible"] for item in sample)
        return sum(item["joint_correct"] for item in sample) / eligible if eligible else None

    result = {"counts": totals, "coverage": ratio("covered", "n"),
              "joint_accuracy_on_known_gt": ratio("joint_correct", "joint_eligible"),
              "joint_ci95_block": block_bootstrap_ci(rows, joint_score) if totals["joint_eligible"] else None,
              "style_accuracy": ratio("style_correct", "n"),
              "multiplicity_accuracy": ratio("multiplicity_correct", "multiplicity_eligible"),
              "color_accuracy": ratio("color_correct", "color_eligible")}
    for field in ("type", "multiplicity", "color"):
        pairs = [(str(row["gt"][field]), str(row["pred"][field])) for row in rows
                 if _known(row["gt"].get(field)) and _known(row["pred"].get(field))]
        if field == "type":
            pairs = [(_style(a), _style(b)) for a, b in pairs]
        result[f"{'style' if field == 'type' else field}_macro_f1"] = macro_f1(pairs)
    return result


def evaluate(artifacts: Path, gt_xml: Path | None = None,
             review_manifest: Path | None = None, self_test: bool = False) -> dict:
    split = [row for row in read_csv(artifacts / "eval_split.csv") if row["split"] == "eval"]
    if len(split) != 597 or len({row["frame_file"] for row in split}) != 597:
        raise ValueError("Expected exact frozen eval split of 597 unique frames")
    pseudo = read_jsonl(artifacts / "pseudo_v1/pseudo_frames.jsonl")
    objects = read_jsonl(artifacts / "objects_v1/object_frames.jsonl")
    if self_test:
        if gt_xml or review_manifest:
            raise ValueError("Pseudo self-test must not use review inputs")
        gt = {row["frame_file"]: {"width": pseudo[row["frame_file"]]["image_width"],
                                  "height": pseudo[row["frame_file"]]["image_height"],
                                  "lanes": pseudo[row["frame_file"]]["clrnet"],
                                  "marking": pseudo[row["frame_file"]]["marking"],
                                  "boxes": objects[row["frame_file"]]["boxes"]} for row in split}
    else:
        if gt_xml is None or review_manifest is None:
            raise ValueError("Real evaluation requires --gt-xml and --review-manifest")
        validate_review_manifest(review_manifest, gt_xml, len(split))
        frame_map = {row["cvat_name"]: row["frame_file"] for row in read_csv(artifacts / "cvat_v1/cvat_frame_map.csv")}
        parsed = parse_cvat(gt_xml)
        if len(parsed) != len(split) or set(parsed) != {name for name, frame in frame_map.items()
                                                       if frame in {row["frame_file"] for row in split}}:
            raise ValueError("CVAT export image names/count do not match frozen eval split")
        gt = {frame_map[name]: value for name, value in parsed.items()}
    osm_path = artifacts / "osm_v1/eval_osm_road.csv"
    osm = {row["frame_file"]: row for row in read_csv(osm_path)} if osm_path.exists() else {}
    results = {"mode": "pseudo_self_consistency" if self_test else "human_reviewed_eval",
               "ground_truth": False if self_test else True, "eval_frames": len(split),
               "lane": {}, "marking": {}, "objects": {"map": None, "status": "pending",
                   "reason": "COCO conversion available; pycocotools/evaluator not approved for this run"}}
    for detector in ("clrnet", "ufld"):
        per_frame = []
        for row in split:
            key = row["frame_file"]
            truth = gt[key]
            pred = pseudo[key][detector]
            true_lanes = pseudo[key][detector] if self_test else truth["lanes"]
            counts = lane_pair_counts(true_lanes, pred, truth["width"], truth["height"])
            ego_lanes = (_nearest_sides(true_lanes, truth["width"]).values()
                         if self_test else (lane for lane in true_lanes if lane.get("side") in ("left", "right")))
            ego_lanes = list(ego_lanes)
            counts["ego_total"] = len(ego_lanes)
            counts["ego_hits"] = sum(lane_pair_counts([lane], pred, truth["width"], truth["height"])["tp"]
                                     for lane in ego_lanes)
            osm_row = osm.get(key, {})
            counts.update({"block_id": row["block_id"], "source": row["source"],
                           "lighting": row["lighting"], "speed_bin": row["road_speed_proxy"],
                           "road_class": osm_row.get("highway_tag") or "unknown"})
            per_frame.append(counts)
        grouped = {}
        for field in ("source", "lighting", "speed_bin", "road_class"):
            values = sorted({row[field] for row in per_frame})
            grouped[field] = {value: _summary([row for row in per_frame if row[field] == value]) for value in values}
        results["lane"][detector] = {**_summary(per_frame), "groups": grouped}
    marks = []
    for row in split:
        key = row["frame_file"]
        for side in ("left", "right"):
            truth = gt[key]["marking"].get(side, {})
            pred = pseudo[key]["marking"].get(side, {})
            osm_row = osm.get(key, {})
            marks.append({"block_id": row["block_id"], "side": side,
                          "source": row["source"], "lighting": row["lighting"],
                          "speed_bin": row["road_speed_proxy"],
                          "road_class": osm_row.get("highway_tag") or "unknown",
                          "gt": truth, "pred": pred,
                          **marking_frame_counts(truth, pred),
                          "joint_eligible": int(all(_known(truth.get(field)) for field in
                                                    ("type", "multiplicity", "color"))),
                          "multiplicity_eligible": int(_known(truth.get("multiplicity"))),
                          "color_eligible": int(_known(truth.get("color")))})
    results["marking"] = _marking_summary(marks)
    results["marking"]["groups"] = {
        field: {value: _marking_summary([item for item in marks if item[field] == value])
                for value in sorted({item[field] for item in marks})}
        for field in ("source", "lighting", "speed_bin", "road_class")}
    gt_boxes = {row["frame_file"]: {"width": gt[row["frame_file"]]["width"],
                                     "height": gt[row["frame_file"]]["height"],
                                     "boxes": gt[row["frame_file"]]["boxes"]} for row in split}
    pred_boxes = {row["frame_file"]: objects[row["frame_file"]] for row in split}
    coco, detections = to_coco(gt_boxes, pred_boxes)
    results["objects"].update({"gt_boxes": len(coco["annotations"]),
                                "pred_boxes": len(detections), "classes": list(BDD_CLASSES)})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--gt-xml", type=Path)
    parser.add_argument("--review-manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.artifacts, args.gt_xml, args.review_manifest, args.self_test)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"mode": result["mode"], "out": str(args.out),
                      "eval_frames": result["eval_frames"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
