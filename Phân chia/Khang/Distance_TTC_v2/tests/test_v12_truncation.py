"""v12 D4: truncation flags, cue multipliers, groups."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from dtt.v12 import truncation as TR


def test_flags_and_groups():
    # boxes: clean, touches left, touches top, touches bottom, touches right + bottom
    x1 = [100, 0, 100, 100, 100]
    y1 = [100, 100, 0, 100, 100]
    x2 = [200, 200, 200, 200, 1242]
    y2 = [200, 200, 200, 375, 375]
    f = TR.touch_flags(x1, y1, x2, y2, 1242, 375, 3.0)
    assert f.tolist() == [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 1]]
    assert TR.groups(f).tolist() == [TR.CLEAN, TR.SIDE, TR.CUT, TR.CUT, TR.CUT]


def test_margin_is_respected():
    assert TR.touch_flags([4.0], [10], [50], [60], 100, 100, 5.0)[0, 0]
    assert not TR.touch_flags([6.0], [10], [50], [60], 100, 100, 5.0)[0, 0]


def test_multipliers():
    f = TR.touch_flags([100, 100, 100], [100, 0, 100], [200, 200, 200], [200, 200, 375], 1242, 375, 3.0)
    m = TR.cue_multipliers(f, dict(margin_px=3, infl_h=4.0, use_width=False, infl_w=2.0, recal=False))
    assert m["h"].tolist() == [1.0, 4.0, 4.0]
    assert np.isinf(m["gp"]).tolist() == [False, False, True]  # ground cue dropped only when the bottom is cut
    assert np.isinf(m["w"]).all()
    m = TR.cue_multipliers(f, dict(margin_px=3, infl_h=4.0, use_width=True, infl_w=2.0, recal=False))
    assert m["w"].tolist()[1:] == [2.0, 2.0] and np.isinf(m["w"][0])  # width cue only for cut heights
    m = TR.cue_multipliers(f, dict(margin_px=3, infl_h=4.0, use_width=False, infl_w=2.0, recal=True))
    assert m["h"].tolist() == [1.0, 1.0, 1.0]  # recal: the group has its own fitted sigma instead of an inflation
