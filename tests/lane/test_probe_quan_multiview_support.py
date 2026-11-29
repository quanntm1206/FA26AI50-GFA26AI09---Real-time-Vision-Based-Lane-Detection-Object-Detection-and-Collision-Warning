import numpy as np

from scripts.probe_quan_multiview_support import view_support


def test_missing_car_never_counts_as_candidate():
    rgb = np.zeros((768, 1024, 3), dtype=np.uint8)
    tags = np.zeros((768, 1024), dtype=np.uint8)
    rgb[500:510, 200:300] = (0, 220, 220)
    tags[500:510, 200:300] = 24
    assert not view_support(rgb, tags, "yellow")["candidate_support"]


def test_paint_near_car_is_only_candidate_not_label():
    rgb = np.zeros((768, 1024, 3), dtype=np.uint8)
    tags = np.zeros((768, 1024), dtype=np.uint8)
    tags[350:481, 350:700] = 14
    rgb[500:510, 350:500] = (0, 220, 220)
    tags[500:510, 350:500] = 24
    result = view_support(rgb, tags, "yellow")
    assert result["candidate_support"]
    assert "label" not in result
