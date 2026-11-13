"""Unit tests for week_object.py helpers (no GPU, no dataset). Run in WSL: python -m pytest -q object_rv2/week/test_week_object.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["WEEK_OUT"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import week_object as W  # noqa: E402


def test_pr_at_greedy_same_class():
    gts = [[2, 0, 0, 10, 10], [0, 20, 20, 30, 30]]
    preds = [[2, 0.9, 0, 0, 10, 10], [2, 0.8, 0, 0, 10, 10], [0, 0.7, 50, 50, 60, 60], [3, 0.6, 20, 20, 30, 30]]
    assert W.pr_at(preds, gts) == (1, 4, 2)          # duplicate car, wrong-place pedestrian, wrong-class truck


def test_pr_at_iou_threshold():
    assert W.pr_at([[2, 0.9, 0, 0, 10, 10]], [[2, 0, 0, 10, 20]]) == (1, 1, 1)   # IoU 0.5 counts
    assert W.pr_at([[2, 0.9, 0, 0, 10, 9]], [[2, 0, 0, 10, 20]]) == (0, 1, 1)    # IoU 0.45 does not


def test_ped_lines_adds_one_copy(tmp_path):
    (tmp_path / "images").mkdir(); (tmp_path / "labels").mkdir()
    lines = []
    for n, lab in (("a", "0 .5 .5 .1 .1\n2 .5 .5 .1 .1"), ("b", "2 .5 .5 .1 .1"), ("c", "")):
        (tmp_path / "labels" / f"{n}.txt").write_text(lab)
        lines.append(str(tmp_path / "images" / f"{n}.jpg"))
    out = W.ped_lines(lines + [lines[0]])          # RFS repeats a line -> each repeat gets its own extra copy
    assert out.count(lines[0]) == 4 and out.count(lines[1]) == 1 and out.count(lines[2]) == 1


def _write(job, res):
    d = W.jd(job); d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(res))


def test_gate_o2_needs_parity_and_g1():
    k = "pt_last_448x800_10000"
    _write("O2_s17", {k: {"mAP50": 0.57, "AP50_per_class": {}}})
    assert W.verdict("O2_s17")["pass"] is False                       # parity missing
    _write("O2_s17", {k: {"mAP50": 0.57}, "pt_last_448x800_2000": {"mAP50": 0.56}, "tflite_448x800_2000": {"mAP50": 0.555},
                      "C": {"pt_last": {"P": 0.70, "R": 0.50}, "tflite": {"P": 0.69, "R": 0.51}}})
    v = W.verdict("O2_s17")
    assert v["pass"] is True and v["A"] and v["C"] and v["value"] == 0.57
    _write("O2_s17", {k: {"mAP50": 0.5672}, "pt_last_448x800_2000": {"mAP50": 0.56}, "tflite_448x800_2000": {"mAP50": 0.56},
                      "C": {"pt_last": {"P": 0.7, "R": 0.5}, "tflite": {"P": 0.7, "R": 0.5}}})
    assert W.verdict("O2_s17")["pass"] is False                       # G1 0.5673 not met
    _write("O2_s17", {k: {"mAP50": 0.58}, "pt_last_448x800_2000": {"mAP50": 0.56}, "tflite_448x800_2000": {"mAP50": 0.545},
                      "C": {"pt_last": {"P": 0.7, "R": 0.5}, "tflite": {"P": 0.7, "R": 0.5}}})
    assert W.verdict("O2_s17")["A"] is False                          # |dA| 0.015 > 0.01


def test_gate_o3_pedestrian():
    k = "pt_last_544x960_10000"
    _write("O3", {k: {"mAP50": 0.58, "AP50_per_class": {"pedestrian": 0.662}}})
    assert W.verdict("O3")["pass"] is True
    _write("O3", {k: {"mAP50": 0.58, "AP50_per_class": {"pedestrian": 0.660}}})
    assert W.verdict("O3")["pass"] is False
    _write("O3", {k: {"mAP50": 0.566, "AP50_per_class": {"pedestrian": 0.70}}})
    assert W.verdict("O3")["pass"] is False


def test_merge_labels_adds_only_unmatched_confident_teacher_boxes():
    gt = ["2 0.5 0.5 0.2 0.2"]
    t = [[2, 0.9, 0.5, 0.5, 0.2, 0.2],      # same as GT -> dropped
         [2, 0.9, 0.1, 0.1, 0.05, 0.05],    # new car -> added
         [2, 0.4, 0.8, 0.8, 0.05, 0.05],    # low conf -> dropped
         [8, 0.9, 0.3, 0.3, 0.05, 0.05],    # traffic light (not in 7) -> dropped
         [3, 0.9, 0.5, 0.5, 0.2, 0.2]]      # truck on the car GT (other class) -> added
    out = W.merge_labels(gt, t)
    assert out[0] == gt[0] and len(out) == 3 and out[1].startswith("2 0.1") and out[2].startswith("3 ")


def test_gate_pilot():
    _write("O2p", {"pt_last_448x800_10000": {"mAP50": 0.5601}})
    assert W.verdict("O2p")["pass"] is True
    _write("O2p", {"pt_last_448x800_10000": {"mAP50": 0.5599}})
    assert W.verdict("O2p")["pass"] is False
