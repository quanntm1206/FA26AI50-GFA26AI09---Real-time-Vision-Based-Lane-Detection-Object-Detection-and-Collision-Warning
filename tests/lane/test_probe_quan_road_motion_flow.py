import numpy as np

from scripts.probe_quan_road_motion_flow import estimate_flow, road_mask


def test_road_mask_excludes_vehicle_and_sky():
    tags = np.zeros((768, 1024), dtype=np.uint8)
    tags[300:500, 100:300] = 1
    tags[300:500, 300:400] = 14
    mask = road_mask(tags)
    assert mask[400, 200] == 255
    assert mask[400, 350] == 0
    assert mask[200, 200] == 0


def test_blank_road_fails_closed():
    gray = np.zeros((768, 1024), dtype=np.uint8)
    tags = np.zeros_like(gray)
    assert estimate_flow(gray, gray, tags, tags)["status"] == "insufficient_features"
