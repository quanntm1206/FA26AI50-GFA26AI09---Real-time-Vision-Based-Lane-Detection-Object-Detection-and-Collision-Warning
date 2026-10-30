"""Unit tests that need no model files: config expansion, online TTC == offline dtt, corridor, VN remap."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas import config as C  # noqa: E402

CFG = C.load_config()
C.add_import_paths(CFG)


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("ZZ_TEST", "X")
    assert C._expand_env("${ZZ_TEST:-{drive}/a}/b") == "X/b"
    monkeypatch.delenv("ZZ_TEST")
    assert C._expand_env("${ZZ_TEST:-{drive}/a}/b") == "{drive}/a/b"
    assert C._fill("{root}/x/{unknown}", {"root": "R"}) == "R/x/{unknown}"


def test_config_resolved():
    for v in CFG["paths"].values():
        assert "{" not in v and "$" not in v, v
    assert CFG["models"]["marking_onnx"].startswith(CFG["paths"]["material"])


def _approach(z0=30.0, v=10.0, fps=10.0, n=12, H=1.5, fy=720.0):
    t = np.arange(n) / fps
    z = z0 - v * t
    return z, fy * H / z  # GT distance, box height in px


def test_online_ttc_matches_offline_dtt():
    from dtt import ttc as T

    from adas.range_ttc import RangeTTC

    fy = 720.0
    rt = RangeTTC(CFG, fy)
    z, h = _approach(fy=fy)
    got = []
    for f, hp in enumerate(h):
        o = [{"track_id": 1, "cls": "car", "box": [0, 0, 10, hp]}]
        got.append(rt.update(f, o)[0]["ttc_s"])
    zhat = T.z_from_box(fy, rt.priors["car"], h)
    _, off = T.ttc_from_scale(np.arange(len(h)), h, zhat, CFG["ttc"])
    w = CFG["ttc"]["window"]
    assert all(g is None for g in got[: w - 1])
    np.testing.assert_allclose(np.array(got[w - 1 :], float), off[w - 1 :], rtol=1e-9)
    # scale-change TTC ~ Z/v at the last frame for constant closing speed (linear fit of ln h -> ~1 % bias)
    assert got[-1] == pytest.approx(z[-1] / 10.0, rel=0.02)


def test_levels_and_receding():
    from adas.range_ttc import RangeTTC

    rt = RangeTTC(CFG, 720.0)
    for f, hp in enumerate(
        np.linspace(80, 60, 6)
    ):  # box shrinks -> moving away -> no TTC
        o = rt.update(f, [{"track_id": 2, "cls": "truck", "box": [0, 0, 10, hp]}])[0]
    assert o["ttc_s"] is None and o["level"] == 0
    rt2 = RangeTTC(CFG, 720.0)
    z, h = _approach(z0=12.0, v=10.0)  # ends at ~1.1 s -> Critical
    for f, hp in enumerate(h):
        o = rt2.update(f, [{"track_id": 3, "cls": "car", "box": [0, 0, 10, hp]}])[0]
    assert o["level"] == 2


def test_corridor_lateral_offset_by_class():
    from adas.corridor import EgoCorridor

    cfg = json.loads(json.dumps(CFG))
    cfg["range"]["class_to_prior"] = {"car": "Car", "bicycle": "Cyclist"}
    cfg["corridor"]["lateral_offset_m"] = {"Car": 2.0}
    ec = EgoCorridor(cfg, fx=700.0, cx=640.0)
    objs = [
        {"box": [690, 500, 730, 600], "z_m": 18.0, "cls": "car"},
        {"box": [690, 500, 730, 600], "z_m": 18.0, "cls": "bicycle"},
    ]
    ec.tag(objs, None)
    assert objs[0]["lateral_m"] == pytest.approx(70 * 20.0 / 700)  # 2.0 m, outside 1.75
    assert objs[1]["lateral_m"] == pytest.approx(70 * 18.0 / 700)  # no offset: 1.8 m
    assert objs[0]["in_path"] is False


def test_corridor_fixed_and_lane():
    from adas.corridor import EgoCorridor

    ec = EgoCorridor(CFG, fx=700.0, cx=640.0)
    objs = [
        {"box": [620, 500, 660, 600], "z_m": 20.0},
        {"box": [1000, 500, 1040, 600], "z_m": 20.0},
    ]
    assert ec.tag(objs, None) == "fixed"
    assert [o["in_path"] for o in objs] == [
        True,
        False,
    ]  # lateral 0 m vs (1020-640)*20/700 = 10.9 m
    H = 720
    left = {"pts": np.array([[500, 720], [600, 500], [640, 432]])}
    right = {"pts": np.array([[900, 720], [760, 500], [700, 432]])}
    b = ec.lane_bounds([left, right], (0, 1), H)
    assert ec.tag(objs, b) == "lane"
    assert [o["in_path"] for o in objs] == [True, False]
    assert ec.lane_bounds([left, right], (-1, -1), H) is None


def test_vn_remap_rule():
    from adas.detect import vn_remap

    objs = [
        {"cls": "motorcycle", "box": [100, 100, 200, 300]},
        {
            "cls": "pedestrian",
            "box": [110, 60, 190, 250],
        },  # 79 % inside the motorcycle -> rider
        {"cls": "pedestrian", "box": [400, 100, 450, 300]},  # alone -> stays
        {"cls": "bicycle", "box": [500, 100, 560, 150]},  # 50 px tall -> motorcycle
        {"cls": "bicycle", "box": [600, 100, 640, 130]},
    ]  # 30 px -> stays
    assert [o["cls"] for o in vn_remap(objs)] == [
        "motorcycle",
        "rider",
        "pedestrian",
        "motorcycle",
        "bicycle",
    ]


def test_class_confusion_matching():
    from adas.cls_eval import frame_confusion, summarize, top_confusions

    names = ["pedestrian", "rider", "car"]
    # right class
    cm = frame_confusion([2], [[0, 0, 10, 10]], [2], [[0, 0, 10, 10]], 3)
    assert cm[2, 2] == 1 and cm.sum() == 1
    # rider called pedestrian: matched despite the wrong class
    cm = frame_confusion([1], [[0, 0, 10, 10]], [0], [[1, 0, 10, 10]], 3)
    assert cm[1, 0] == 1 and cm.sum() == 1
    # IoU 0.4 -> one miss + one background
    cm = frame_confusion([2], [[0, 0, 10, 10]], [2], [[0, 0, 4, 10]], 3)
    assert cm[2, 3] == 1 and cm[3, 2] == 1 and cm.sum() == 2
    # one-to-one: two predictions on one GT -> 1 match + 1 background
    cm = frame_confusion(
        [2], [[0, 0, 10, 10]], [2, 2], [[0, 0, 10, 10], [0, 0, 9, 10]], 3
    )
    assert cm[2, 2] == 1 and cm[3, 2] == 1
    tot = frame_confusion(
        [1, 2],
        [[0, 0, 10, 10], [20, 0, 30, 10]],
        [0, 2],
        [[0, 0, 10, 10], [20, 0, 30, 10]],
        3,
    )
    s = summarize(tot, names)
    assert s["class_acc_micro"] == 0.5 and s["per_class"]["rider"]["class_acc"] == 0.0
    assert (
        s["per_class"]["car"]["match_rate"] == 1.0
        and s["per_class"]["pedestrian"]["n_gt"] == 0
    )
    assert top_confusions(tot, names)[0] == {
        "gt": "rider",
        "pred": "pedestrian",
        "n": 1,
        "share_of_gt_matched": 1.0,
    }
    assert (
        s["per_class"]["pedestrian"]["pred_purity"] == 0.0
        and s["per_class"]["car"]["pred_purity"] == 1.0
    )
