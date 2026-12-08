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
    cfg = json.loads(json.dumps(CFG))
    cfg["ttc"]["filter"] = "ls5"  # this test checks the window-LS path against offline dtt
    rt = RangeTTC(cfg, fy)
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


def test_lateral_uses_its_own_prior_and_range_keeps_near():
    from adas.corridor import EgoCorridor
    from adas.range_ttc import RangeTTC, load_priors

    near, lat = load_priors(CFG), load_priors(CFG, "lateral_priors_json")
    assert lat["car"] > near["car"]
    o = {"track_id": 1, "cls": "car", "box": [690, 500, 730, 600]}
    RangeTTC(CFG, 700.0).update(0, [o])
    assert o["z_m"] == pytest.approx(700.0 * near["car"] / 100)
    assert o["z_lat_m"] == pytest.approx(700.0 * lat["car"] / 100)
    EgoCorridor(CFG, fx=700.0, cx=640.0).tag([o], None)
    assert o["lateral_m"] == pytest.approx(70 * o["z_lat_m"] / 700)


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


def test_ground_fusion_off_by_default_and_on_with_offset():
    from adas.range_fusion import GroundFusion
    from adas.range_ttc import RangeTTC

    assert RangeTTC(CFG, 720.0).fusion is None  # default config: plain V2-M
    cfg = json.loads(json.dumps(CFG))
    cfg["range"]["fusion_gp"].update(enabled=True, offset_min_n=3)
    gf = GroundFusion(cfg, 720.0, 180.0)
    # objects on a flat road whose ground-plane distance reads 10 % far, V2-M exact
    objs = [{"box": [0.0, 0.0, 10.0, 180.0 + 720.0 * gf.cam_h / (z * 1.1)], "z_m": z} for z in (10.0, 15.0, 20.0)]
    for o in objs:
        o["box"][1] = o["box"][3] - 100.0  # tall enough to count for the offset
    gf.update([dict(o) for o in objs[:2]], img_h=10_000)  # 2 < min_n: no fusion yet
    assert gf.offset() is None
    out = gf.update([dict(o) for o in objs], img_h=10_000)
    assert gf.offset() == pytest.approx(np.log(1.1))
    for o, z in zip(out, (10.0, 15.0, 20.0)):
        assert o["z_v2m_m"] == z and o["z_m"] == pytest.approx(z, rel=0.03)  # both cues agree after the offset


def test_ground_fusion_rejects_implausible_offset():
    from adas.range_fusion import GroundFusion

    cfg = json.loads(json.dumps(CFG))
    cfg["range"]["fusion_gp"].update(enabled=True, offset_min_n=3)
    gf = GroundFusion(cfg, 720.0, 180.0)
    # ground plane reads 2x far (e.g. camera tilted): offset log(2) is outside [0.7, 1.4] -> V2-M kept
    objs = [{"box": [0.0, 0.0, 10.0, 180.0 + 720.0 * gf.cam_h / (z * 2.0)], "z_m": z} for z in (10.0, 15.0, 20.0)]
    for o in objs:
        o["box"][1] = o["box"][3] - 100.0
    out = gf.update([dict(o) for o in objs], img_h=10_000)
    assert all(o["fuc_status"] == "offset_rejected" and o["z_m"] == o["z_v2m_m"] for o in out)
