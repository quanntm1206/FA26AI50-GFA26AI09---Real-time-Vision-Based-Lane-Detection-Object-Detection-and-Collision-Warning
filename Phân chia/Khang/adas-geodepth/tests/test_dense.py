import numpy as np

from geodepth.depth.dense import box_depth_median


def test_box_scaled_to_depth_resolution():
    depth = np.full((100, 200), 50.0, np.float32)
    depth[25:50, 50:100] = 10.0  # object box [500,250,1000,500] in a 2000x1000 image
    v = box_depth_median(depth, [500, 250, 1000, 500], image_wh=(2000, 1000), core_frac=0.5)
    assert v == 10.0


def test_box_outside_returns_nan():
    depth = np.ones((10, 10), np.float32)
    assert np.isnan(box_depth_median(depth, [50, 50, 60, 60], image_wh=(10, 10), core_frac=1.0))
