import numpy as np

from scripts.label_quan_wheel_semantic import label_frame


def _frame(stripe_y: int, *, hide_right: bool = False):
    rgb = np.zeros((768, 1024, 3), dtype=np.uint8)
    tags = np.zeros((768, 1024), dtype=np.uint8)
    depth = np.ones((768, 1024), dtype=np.float32)
    tags[350:481, 354:812] = 14
    rgb[stripe_y - 3:stripe_y + 4, :354] = (0, 220, 220)
    tags[stripe_y - 3:stripe_y + 4, :354] = 24
    if not hide_right:
        rgb[stripe_y - 3:stripe_y + 4, 812:] = (0, 220, 220)
        tags[stripe_y - 3:stripe_y + 4, 812:] = 24
    return rgb, tags, depth


def test_bracketed_stripe_labels_both_states():
    assert label_frame(*_frame(530), side="left", target_color="yellow")["label"] == "not_crossed"
    assert label_frame(*_frame(430), side="left", target_color="yellow")["label"] == "crossed"


def test_missing_far_side_support_fails_closed():
    result = label_frame(*_frame(430, hide_right=True), side="left", target_color="yellow")
    assert result["label"] == "unknown"
    assert result["reason_codes"]


def test_invalid_depth_fails_closed():
    rgb, tags, depth = _frame(530)
    depth[0, 0] = np.nan
    assert label_frame(rgb, tags, depth, side="left", target_color="yellow")["label"] == "unknown"
