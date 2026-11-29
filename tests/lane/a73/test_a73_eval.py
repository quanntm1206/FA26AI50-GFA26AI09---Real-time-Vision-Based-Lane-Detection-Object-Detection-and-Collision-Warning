import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "a73_eval", Path(__file__).resolve().parents[3] / "scripts/lane/a73_eval.py"
)
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)


def lane(x):
    return {"points": [[x, 900], [x + 100, 400]]}


def test_culane_style_mask_matching_identical_and_far_shift():
    same = ev.lane_pair_counts([lane(400)], [lane(400)], 1920, 1080)
    assert same == {"tp": 1, "fp": 0, "fn": 0}
    shifted = ev.lane_pair_counts([lane(400)], [lane(1400)], 1920, 1080)
    assert shifted == {"tp": 0, "fp": 1, "fn": 1}


def test_marking_coverage_and_style_color_errors_are_separate():
    gt = {"type": "broken", "multiplicity": "single", "color": "yellow"}
    assert ev.marking_frame_counts(gt, {"type": "dashed", "multiplicity": "single", "color": "yellow"}) == {
        "n": 1, "covered": 1, "joint_correct": 1, "style_correct": 1,
        "multiplicity_correct": 1, "color_correct": 1,
    }
    wrong = ev.marking_frame_counts(gt, {"type": "broken", "multiplicity": "single", "color": "white"})
    assert wrong["covered"] == 1 and wrong["joint_correct"] == 0 and wrong["style_correct"] == 1
    missing = ev.marking_frame_counts(gt, {"type": None})
    assert missing["covered"] == 0 and missing["joint_correct"] == 0


def test_human_review_manifest_rejects_pseudo_and_hash_mismatch(tmp_path):
    xml = tmp_path / "labels.xml"
    xml.write_text("<annotations/>", encoding="utf-8")
    manifest = tmp_path / "review.json"
    manifest.write_text(json.dumps({"status": "pseudo", "reviewed_by": "reviewer",
                                    "reviewed_frames": 597,
                                    "annotation_sha256": hashlib.sha256(xml.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="human_reviewed"):
        ev.validate_review_manifest(manifest, xml, 597)
    manifest.write_text(json.dumps({"status": "human_reviewed", "reviewed_by": "reviewer",
                                    "reviewed_frames": 597, "annotation_sha256": "wrong"}))
    with pytest.raises(ValueError, match="SHA-256"):
        ev.validate_review_manifest(manifest, xml, 597)


def test_coco_conversion_preserves_class_order_bbox_and_score():
    gt = {"one.jpg": {"width": 100, "height": 80, "boxes": [{"label": "car", "xyxy": [10, 20, 30, 50]}]}}
    pred = {"one.jpg": {"boxes": [{"label": "car", "xyxy": [10, 20, 30, 50], "confidence": 0.8}]}}
    coco, detections = ev.to_coco(gt, pred)
    assert len(coco["categories"]) == 10
    assert coco["annotations"][0]["bbox"] == [10, 20, 20, 30]
    assert detections[0]["score"] == 0.8
    assert coco["annotations"][0]["category_id"] == detections[0]["category_id"]


def test_block_bootstrap_does_not_sample_individual_frames():
    frames = [
        {"block_id": "a", "tp": 2, "fp": 0, "fn": 0},
        {"block_id": "a", "tp": 1, "fp": 0, "fn": 0},
        {"block_id": "b", "tp": 1, "fp": 0, "fn": 0},
    ]
    ci = ev.block_bootstrap_ci(frames, ev.lane_f1, iterations=30, seed=17)
    assert ci == {"n_blocks": 2, "low": 1.0, "high": 1.0}


def test_pseudo_self_test_compares_each_detector_to_itself_and_skips_unknown_gt_color(tmp_path):
    import csv

    rows = []
    lanes = []
    objects = []
    for index in range(597):
        key = f"frame_{index}.jpg"
        rows.append({"split": "eval", "block_id": f"block_{index // 100}",
                     "frame_file": key, "source": "A73", "lighting": "day",
                     "road_speed_proxy": "low_<30"})
        clrnet = [lane(400)] if index == 0 else []
        ufld = [lane(1400)] if index == 0 else []
        marking = {"left": {"type": "broken", "multiplicity": "single", "color": "white"},
                   "right": {"type": "broken", "multiplicity": "single", "color": None}} if index == 0 else {}
        lanes.append({"frame_file": key, "image_width": 1920, "image_height": 1080,
                      "clrnet": clrnet, "ufld": ufld, "marking": marking})
        objects.append({"frame_file": key, "boxes": []})
    with (tmp_path / "eval_split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for folder, filename, items in (("pseudo_v1", "pseudo_frames.jsonl", lanes),
                                    ("objects_v1", "object_frames.jsonl", objects)):
        target = tmp_path / folder
        target.mkdir()
        (target / filename).write_text("\n".join(json.dumps(item) for item in items) + "\n")
    result = ev.evaluate(tmp_path, self_test=True)
    assert result["ground_truth"] is False
    assert result["lane"]["clrnet"]["lane_f1"] == 1
    assert result["lane"]["ufld"]["lane_f1"] == 1
    assert result["marking"]["joint_accuracy_on_known_gt"] == 1
    assert result["lane"]["clrnet"]["ego_lane_detection_rate"] == 1
    assert result["marking"]["style_macro_f1"] == 1


def test_macro_f1_and_abstentions_are_separate():
    assert ev.macro_f1([("solid", "solid"), ("broken", "solid")]) == pytest.approx(1 / 3)
    assert ev.macro_f1([]) is None


def test_cvat_parser_does_not_silently_drop_unknown_object_class(tmp_path):
    xml = tmp_path / "labels.xml"
    xml.write_text('''<annotations><version>1.1</version><image id="0" name="a.jpg" width="100" height="100">
<box label="unmapped" xtl="1" ytl="2" xbr="3" ybr="4"/></image></annotations>''')
    with pytest.raises(ValueError, match="Unknown CVAT label"):
        ev.parse_cvat(xml)
