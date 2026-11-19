"""Tests of scripts/eval/bdd_val_list.py: box conversion, label parsing, the test-split refusal and the CLI on synthetic files.

No dataset images are read: image sizes are injected, or a 1 pixel PNG is written to tmp_path.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import bdd_val_list as bv  # noqa: E402

NAMES10 = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
NAMES = {i: n for i, n in enumerate(NAMES10)}


# ---- yolo_to_xyxy

def test_yolo_to_xyxy_centered_box():
    # centre (0.5, 0.5), 0.2 x 0.4 of 1280 x 720: x 512..768, y 216..504
    assert bv.yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, 1280, 720) == pytest.approx((512.0, 216.0, 768.0, 504.0))


def test_yolo_to_xyxy_corner_box():
    # centre (0.25, 0.75), 0.5 x 0.5 of 200 x 100: x 0..100, y 50..100
    assert bv.yolo_to_xyxy(0.25, 0.75, 0.5, 0.5, 200, 100) == pytest.approx((0.0, 50.0, 100.0, 100.0))


def test_yolo_to_xyxy_full_image():
    assert bv.yolo_to_xyxy(0.5, 0.5, 1.0, 1.0, 640, 480) == pytest.approx((0.0, 0.0, 640.0, 480.0))


# ---- label parsing

def test_parse_label_lines_keeps_seven_classes_by_name():
    lines = ["2 0.5 0.5 0.2 0.4", "8 0.1 0.1 0.1 0.1", "5 0.5 0.5 0.1 0.1", "", "6 0.25 0.75 0.5 0.5"]
    boxes, skipped, malformed = bv.parse_label_lines(lines, NAMES, 1280, 720)
    assert [b["cls"] for b in boxes] == ["car", "motorcycle"]
    assert boxes[0] == {"cls": "car", "conf": 1.0, "x1": 512.0, "y1": 216.0, "x2": 768.0, "y2": 504.0}
    assert (boxes[1]["x1"], boxes[1]["y1"], boxes[1]["x2"], boxes[1]["y2"]) == (0.0, 360.0, 640.0, 720.0)
    assert dict(skipped) == {"traffic light": 1, "train": 1}
    assert malformed == 0


def test_parse_label_lines_counts_malformed_and_unknown_ids():
    lines = ["2 0.5 0.5 0.2", "x 0.5 0.5 0.2 0.4", "2 0.5 0.5 0.2 0.4 0.1", "42 0.5 0.5 0.2 0.4"]
    boxes, skipped, malformed = bv.parse_label_lines(lines, NAMES, 100, 100)
    assert boxes == []
    assert malformed == 3
    assert dict(skipped) == {"id42": 1}


def test_names_from_yaml_list_and_dict():
    assert bv.names_from_yaml({"names": ["Car", " Bus"]}) == {0: "car", 1: "bus"}
    assert bv.names_from_yaml({"names": {0: "pedestrian", 2: "car"}}) == {0: "pedestrian", 2: "car"}


def test_label_path_for_swaps_last_images_dir():
    assert bv.label_path_for(Path("/d/images/val/a.jpg")) == Path("/d/labels/val/a.txt")
    assert bv.label_path_for(Path("/d/images/x/images/val/a.jpg")) == Path("/d/images/x/labels/val/a.txt")


# ---- refusal

def test_refuse_test_split_name_and_entry():
    with pytest.raises(bv.SplitRefused):
        bv.refuse_test("test")
    with pytest.raises(bv.SplitRefused):
        bv.refuse_test("val", "images/Test")
    bv.refuse_test("val", "images/val")


# ---- build_gt / filter

def test_build_gt_with_injected_size_and_labels():
    labels = {Path("/d/labels/val/a.txt"): ["2 0.5 0.5 0.2 0.4", "9 0.5 0.5 0.1 0.1"], Path("/d/labels/val/b.txt"): None}
    images, stats = bv.build_gt([Path("/d/images/val/a.jpg"), Path("/d/images/val/b.jpg")], NAMES,
                                lambda p: (1280, 720), lambda lp: labels[lp])
    assert [im["w"] for im in images] == [1280, 1280]
    assert len(images[0]["boxes"]) == 1 and images[1]["boxes"] == []
    assert stats == {"skipped_classes": {"traffic sign": 1}, "malformed_lines": 0, "images_without_label": 1}


def test_filter_images_by_conf_keeps_images_and_threshold_is_inclusive():
    doc = {"images": [{"path": "a", "w": 10, "h": 10, "boxes": [{"cls": "car", "conf": 0.5, "x1": 0, "y1": 0, "x2": 1, "y2": 1},
                                                              {"cls": "bus", "conf": 0.49, "x1": 0, "y1": 0, "x2": 1, "y2": 1}]},
                      {"path": "b", "w": 10, "h": 10, "boxes": []}]}
    out = bv.filter_images_by_conf(doc, 0.5)
    assert [im["path"] for im in out] == ["a", "b"]
    assert [b["cls"] for b in out[0]["boxes"]] == ["car"]
    assert len(doc["images"][0]["boxes"]) == 2  # input unchanged


# ---- CLI on files in tmp_path

def _make_dataset(tmp_path, split_dir="val"):
    root = tmp_path / "ds"
    img_dir = root / "images" / split_dir
    lab_dir = root / "labels" / split_dir
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)
    (img_dir / "a.jpg").write_bytes(b"")
    (lab_dir / "a.txt").write_text("2 0.5 0.5 0.2 0.4\n8 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    ycfg = tmp_path / "data.yaml"
    ycfg.write_text(json.dumps({"path": str(root), split_dir: f"images/{split_dir}", "val": f"images/{split_dir}",
                                "names": NAMES10}), encoding="utf-8")  # JSON is valid YAML
    return ycfg


def test_main_refuses_test_split_with_exit_2(tmp_path, capsys):
    ycfg = _make_dataset(tmp_path, "test")
    out_list, out_gt = tmp_path / "l.txt", tmp_path / "g.json"
    assert bv.main(["--data-yaml", str(ycfg), "--split", "test", "--out-list", str(out_list), "--out-gt", str(out_gt)]) == 2
    assert not out_list.exists() and not out_gt.exists()
    assert "test" in capsys.readouterr().err


def test_main_refuses_val_entry_pointing_at_test_dir(tmp_path):
    ycfg = _make_dataset(tmp_path, "test")  # `val` key points at images/test
    out_list, out_gt = tmp_path / "l.txt", tmp_path / "g.json"
    assert bv.main(["--data-yaml", str(ycfg), "--out-list", str(out_list), "--out-gt", str(out_gt)]) == 2
    assert not out_list.exists()


def test_main_writes_list_and_gt(tmp_path, capsys):
    pil = pytest.importorskip("PIL.Image")
    ycfg = _make_dataset(tmp_path)
    img = tmp_path / "ds" / "images" / "val" / "a.jpg"
    pil.new("RGB", (1280, 720)).save(img)  # synthetic image, only its size is read
    out_list, out_gt = tmp_path / "l.txt", tmp_path / "g.json"
    assert bv.main(["--data-yaml", str(ycfg), "--out-list", str(out_list), "--out-gt", str(out_gt)]) == 0
    assert out_list.read_text(encoding="utf-8").split() == [str(img)]
    gt = json.loads(out_gt.read_text(encoding="utf-8"))
    assert gt["images"] == [{"path": str(img), "w": 1280, "h": 720,
                             "boxes": [{"cls": "car", "conf": 1.0, "x1": 512.0, "y1": 216.0, "x2": 768.0, "y2": 504.0}]}]
    assert gt["params"]["skipped_classes"] == {"traffic light": 1}
    assert json.loads(capsys.readouterr().out)["boxes"] == 1


def test_main_pseudo_gt(tmp_path):
    src = tmp_path / "teacher.json"
    src.write_text(json.dumps({"params": {"x": 1}, "images": [
        {"path": "a", "w": 10, "h": 10, "boxes": [{"cls": "car", "conf": 0.9, "x1": 0, "y1": 0, "x2": 5, "y2": 5},
                                                  {"cls": "car", "conf": 0.2, "x1": 0, "y1": 0, "x2": 5, "y2": 5}]}]}), encoding="utf-8")
    out = tmp_path / "pseudo.json"
    assert bv.main(["--pseudo-gt-from", str(src), "--min-conf", "0.5", "--out-gt", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [b["conf"] for b in doc["images"][0]["boxes"]] == [0.9]
    assert doc["params"]["min_conf"] == 0.5
