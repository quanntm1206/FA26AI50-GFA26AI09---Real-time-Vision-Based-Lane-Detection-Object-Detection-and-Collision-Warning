"""amendment_56a: owner lane labels (full frame <-> app crop) and the owner ego-lane match."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lane"))
sys.path.insert(0, str(ROOT / "scripts" / "phone"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "lane" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


OL = _load("owner_lane_labels")
OE = _load("owner_ego_eval")


def full_line(x0, x1, y0=873.0, y1=520.0, n=20):
    ys = np.linspace(y0, y1, n)
    return [[float(x0 + (x1 - x0) * (y0 - y) / (y0 - y1)), float(y)] for y in ys]


def test_round_trip_full_crop_full_within_1px():
    pts = np.array(full_line(540.0, 780.0))
    crop = OL.full_to_crop(pts, 1920, 1080)
    assert crop[:, 1].min() >= 270 and crop[:, 1].max() <= 590 + 1e-6
    back = OL.crop_to_full(crop, 1920, 1080)
    assert np.abs(back - pts).max() <= 1.0


def test_crop_rows_clipped_and_empty_line_is_none():
    # a line from the frame bottom (y 1000) up to y 400 is cut to the crop rows 270..590 (full-frame y 498.8 .. 873)
    line = [[500.0, 1000.0], [700.0, 400.0]]
    lane = OL.owner_slot(str(line), 1920, 1080)
    assert lane is not None and abs(lane[:, 1].min() - 270) < 1e-6 and abs(lane[:, 1].max() - 590) < 1e-6
    back = OL.crop_to_full(lane, 1920, 1080)
    assert abs(back[:, 1].min() - (183 + 270 * 690 / 590)) < 1e-6
    assert OL.owner_slot("", 1920, 1080) is None and OL.owner_slot("[]", 1920, 1080) is None
    assert OL.clip_rows(np.array([[0.0, 100.0], [10.0, 200.0]])) is None


def _item(fid, left, right, split="val", kind="hard", edited=False):
    import json
    return {"frame_id": fid, "split": split, "kind": kind, "edited": edited,
            "left": json.dumps(left) if left else "", "right": json.dumps(right) if right else ""}


def test_model_equal_to_owner_is_100_percent_and_shift_or_missing_fails():
    l1, r1 = full_line(560, 780), full_line(1450, 1180)
    items = [_item("a", l1, r1), _item("b", l1, None, kind="rand", edited=True), _item("c", None, None, split="train")]
    pairs = {"a": (l1, r1), "b": (l1, None), "c": (None, None)}
    s = OE.summarize(OE.score_frames(items, pairs))
    assert s["val_all"]["frame_match_pct"] == 100.0 and s["val_hard"]["n"] == 1 and s["val_edited"]["n"] == 1
    assert s["train_all"]["frame_match_pct"] == 100.0
    shifted = [[x + 60.0, y] for x, y in l1]
    bad = OE.summarize(OE.score_frames(items, {"a": (shifted, r1), "b": (l1, r1), "c": (None, None)}))
    assert bad["val_all"]["frame_match_pct"] == 0.0 and bad["val_all"]["ego_right_pct"] == 50.0
    assert bad["val_all"]["mismatched"] == ["a", "b"]
    assert bad["val_all"]["ego_left_pct"] == 50.0
