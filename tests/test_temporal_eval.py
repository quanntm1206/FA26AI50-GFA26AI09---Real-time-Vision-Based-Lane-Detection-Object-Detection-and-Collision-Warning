import math

from geodepth.eval.temporal import frame_index, gt_ttc


def test_frame_index_parses_runtime_frame_id():
    assert frame_index("0003_000127") == 127


def test_gt_ttc_closing_and_not_closing():
    ranges = {i: 20.0 - 0.5 * i for i in range(10)}  # 5 m/s closing at 0.1 s/frame
    t = gt_ttc(ranges, 9, dt=0.1, window=5)
    assert math.isclose(t, ranges[9] / 5.0, rel_tol=1e-9)
    assert gt_ttc({i: 20.0 + 0.1 * i for i in range(10)}, 9, dt=0.1, window=5) is None
    assert gt_ttc({9: 10.0}, 9, dt=0.1, window=5) is None  # not enough history
