"""Run: python -m tests.test_matching   (or pytest)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.matching import greedy_match


def test_two_gt_one_detection_only_one_gets_it():
    gt = np.array([[0, 0, 100, 100], [10, 0, 110, 100]], float)     # both overlap the detection
    det = np.array([[5, 0, 105, 100]], float)
    d, iou = greedy_match(gt, det, 0.5)
    assert sorted(d) == [-1, 0]                                      # exactly one GT matched
    assert iou[d == 0][0] > 0.5


def test_highest_iou_wins_and_threshold():
    gt = np.array([[0, 0, 100, 100], [200, 0, 300, 100]], float)
    det = np.array([[0, 0, 100, 100], [0, 0, 90, 100], [400, 0, 500, 100]], float)
    d, iou = greedy_match(gt, det, 0.5)
    assert list(d) == [0, -1] and iou[0] == 1.0                      # exact box wins, second GT has no overlapping det


if __name__ == "__main__":
    test_two_gt_one_detection_only_one_gets_it(); test_highest_iou_wins_and_threshold()
    print("test_matching: OK")
