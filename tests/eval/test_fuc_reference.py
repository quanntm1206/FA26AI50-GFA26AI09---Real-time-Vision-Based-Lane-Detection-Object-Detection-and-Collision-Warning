"""Tests of scripts/eval/fuc_reference.py (and the pure functions of scripts/eval/kitti_layer_a.py): numbers computed by hand.

No GPU, no images, no network. The test that runs the real FUc reference (adas RangeTTC + dtt, loaded by
scripts/phone/make_depth_ttc_golden.py) is skipped when git, the pipeline repo or dtt (numpy + scipy / pandas) are not available;
override the locations with FUC_PIPELINE_REPO and FUC_DTT_ROOT.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import fuc_reference as fr  # noqa: E402
import kitti_layer_a as la  # noqa: E402

CAR_PRIOR_M = 1.5435593040363456  # Car in Distance_TTC_v2 protocols/priors_near_v2m.json (class_to_prior: car -> Car)


def teacher_frame(ms, boxes, w=1280, h=720):
    return {"video_ms": ms, "img_w": w, "img_h": h, "boxes": boxes}


def box(cls, x1, y1, x2, y2, conf=0.9):
    return {"cls": cls, "conf": conf, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


class FakeRangeTTC:
    """Stands in for adas RangeTTC: z_m = fy * 1.5 / box height, FUc status warmup. Records the calls."""

    def __init__(self, fy, cy, cam_h):
        self.fy, self.cy, self.cam_h = fy, cy, cam_h
        self.calls = []

    def update(self, frame, objects, img_h=None):
        self.calls.append((frame, [dict(o) for o in objects], img_h))
        for o in objects:
            h = max(o["box"][3] - o["box"][1], 1.0)
            o["z_v2m_m"] = o["z_m"] = self.fy * 1.5 / h
            o["fuc_status"] = "warmup"
        return objects


def fake_factory(holder):
    def make(fy, cy, cam_h):
        holder.append(FakeRangeTTC(fy, cy, cam_h))
        return holder[-1]
    return make


CALIB = {"fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0, "cam_h_m": 1.5}


# ---------------------------------------------------------------- calibration

def test_resolve_calib_as_given_without_ref_size():
    c = fr.resolve_calib(CALIB, 1280, 720)
    assert (c["fx"], c["fy"], c["cx"], c["cy"], c["cam_h_m"], c["bumper_m"]) == (1000.0, 1000.0, 640.0, 360.0, 1.5, 0.0)


def test_resolve_calib_scales_like_the_app():
    # a73_calib.json rule: fy = REF_FY * width / 4000 (RangeSizePrior.fyForFrameWidth), principal point = frame centre
    calib = json.loads((ROOT / "scripts" / "eval" / "a73_calib.json").read_text(encoding="utf-8"))
    c = fr.resolve_calib(calib, 1280, 720)
    assert c["fy"] == pytest.approx(2663.16 * 1280 / 4000.0)       # 852.2112
    assert c["fy"] == pytest.approx(852.2112)
    assert (c["cx"], c["cy"]) == (640.0, 360.0)
    assert c["cam_h_m"] == 1.5 and c["bumper_m"] == 1.6


def test_a73_calib_json_passes_load_calib():
    c = fr.load_calib(ROOT / "scripts" / "eval" / "a73_calib.json")
    assert c["fy"] == 2663.16 and c["cam_h_m"] == 1.5 and c["ref_img_w"] == 4000


def test_load_calib_rejects_missing_and_bad(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"fx": 1, "fy": 1, "cx": 1, "cy": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="cam_h_m"):
        fr.load_calib(p)
    p.write_text(json.dumps({**CALIB, "fy": -5}), encoding="utf-8")
    with pytest.raises(ValueError, match="fy"):
        fr.load_calib(p)


def test_frame_size_must_be_single():
    with pytest.raises(ValueError):
        fr.frame_size([teacher_frame(0, []), teacher_frame(1000, [], w=640, h=360)])
    with pytest.raises(ValueError):
        fr.frame_size([{"video_ms": 0, "boxes": []}])


# ---------------------------------------------------------------- plumbing with a stand-in reference

def test_fuc_reference_hand_range_with_bumper():
    holder = []
    frames = [teacher_frame(0, [box("car", 100, 200, 180, 300)])]       # h = 100 px -> z = 1000 * 1.5 / 100 = 15.0 m
    out, summ, cam = fr.fuc_reference(frames, CALIB, fake_factory(holder), bumper_m=1.6)
    o = out[0]["objects"][0]
    assert o["range_cam_m"] == pytest.approx(15.0)
    assert o["range_m"] == pytest.approx(13.4)
    assert o["fuc_status"] == "warmup" and o["cls"] == "car"
    assert (holder[0].fy, holder[0].cy, holder[0].cam_h) == (1000.0, 360.0, 1.5)
    assert holder[0].calls[0][2] == 720                                  # img_h passed to the reference
    assert summ["objects"] == 1 and summ["fuc_status"] == {"warmup": 1}


def test_fuc_reference_range_floored_at_zero_like_the_app():
    out, _, _ = fr.fuc_reference([teacher_frame(0, [box("car", 0, 0, 10, 1000)])], CALIB, fake_factory([]), bumper_m=1.6)
    o = out[0]["objects"][0]
    assert o["range_cam_m"] == pytest.approx(1.5)                        # 1000 * 1.5 / 1000
    assert o["range_m"] == 0.0                                           # 1.5 - 1.6 < 0 -> 0, which phone_vs_teacher_range skips


def test_fuc_reference_filters_conf_and_unmapped_classes():
    holder = []
    frames = [teacher_frame(0, [box("car", 0, 0, 10, 100, conf=0.49), box("Truck", 0, 0, 10, 50, conf=0.5),
                                box("traffic light", 0, 0, 10, 20), box("bus", 0, 0, 10, 100, conf=0.7)])]
    out, summ, _ = fr.fuc_reference(frames, CALIB, fake_factory(holder), conf_min=0.5)
    assert [o["cls"] for o in out[0]["objects"]] == ["truck", "bus"]     # class names mapped, order kept
    assert summ["boxes_below_conf_min"] == 1
    assert summ["unmapped_teacher_classes"] == {"traffic light": 1}
    ids = [o["track_id"] for o in holder[0].calls[0][1]]
    assert len(set(ids)) == len(ids) == 2                                # unique track ids


def test_fuc_reference_frames_in_video_order_one_update_each():
    holder = []
    frames = [teacher_frame(2000, [box("car", 0, 0, 10, 100)]), teacher_frame(0, [box("car", 0, 0, 10, 100)]),
              teacher_frame(1000, [])]
    out, summ, _ = fr.fuc_reference(frames, CALIB, fake_factory(holder))
    assert [f["video_ms"] for f in out] == [0, 1000, 2000]
    assert [c[0] for c in holder[0].calls] == [0, 2]                     # the empty frame makes no update call
    assert summ["frames"] == 3 and summ["objects"] == 2
    assert out[1]["objects"] == []


def test_fuc_reference_needs_frames():
    with pytest.raises(ValueError):
        fr.fuc_reference([], CALIB, fake_factory([]))


def test_cli_parser_defaults():
    a = fr.build_parser().parse_args(["--teacher", "t.json", "--calib", "c.json", "--out", "o.json"])
    assert a.conf_min == 0.5 and a.bumper_m is None and a.teacher == "t.json"


# ---------------------------------------------------------------- the real reference

def test_real_reference_hand_computed_range():
    repo = os.environ.get("FUC_PIPELINE_REPO", fr.DEFAULT_REPO)
    dtt = os.environ.get("FUC_DTT_ROOT", fr.DEFAULT_DTT)
    try:
        make = fr.build_range_ttc_factory(repo, dtt)
        make(1000.0, 360.0, 1.5)
    except Exception as e:  # git / pipeline repo / dtt not available here
        pytest.skip(f"reference not loadable: {type(e).__name__}: {e}")
    # one car, h = 100 px, y2 = 300 above the horizon row 360 (no ground cue), a single detection (warmup): range = V2-M = fy * H / h
    frames = [teacher_frame(0, [box("car", 100, 200, 180, 300)])]
    out, _, _ = fr.fuc_reference(frames, CALIB, make, bumper_m=0.0)
    o = out[0]["objects"][0]
    assert o["fuc_status"] == "warmup"
    assert o["range_cam_m"] == pytest.approx(1000.0 * CAR_PRIOR_M / 100.0, rel=1e-9)   # 15.435593040363456 m
    assert o["range_m"] == pytest.approx(15.435593040363456, rel=1e-9)
    assert o["v2m_cam_m"] == pytest.approx(o["range_cam_m"])


# ---------------------------------------------------------------- kitti_layer_a pure functions

def row(frame, x1, y1, x2, y2, rng, gt=None, cls="car"):
    return {"frame": frame, "cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "range_m": rng,
            "z_near": float("nan") if gt is None else gt}


def replay_json():
    def variant(abs_rel):
        return {"kind": "base", "sequences": ["0000"], "boot": None,
                "metrics": {"distance": {"n": 5, "abs_rel": abs_rel, "delta10": 0.5, "bias": 0.0,
                                         "by_bin": {"0-20": abs_rel, "20-40": None, "40-inf": None}}}}
    return {"runs": [{"dir": "R0_0000", "seq": "0000", "range": "app", "ttc": "app"},
                     {"dir": "R2_0000", "seq": "0000", "range": "fuc", "ttc": "app"},
                     {"dir": "T1_0000", "seq": "0000", "range": "app", "ttc": "ls5"}],
            "variants": {"range=app,ttc=app,lead=app": variant(0.0997), "range=v2m,ttc=app,lead=app": variant(0.0896),
                         "range=fuc,ttc=app,lead=app": variant(0.0792)}}


def test_range_runs_keeps_only_ttc_app():
    plan = la.range_runs(replay_json())
    assert plan == {"app": {"0000": "R0_0000"}, "v2m": {}, "fuc": {"0000": "R2_0000"}}


def test_find_runs_reports_missing(tmp_path):
    (tmp_path / "R0_0000").mkdir()
    (tmp_path / "R0_0000" / "tracks.csv").write_text("x\n", encoding="utf-8")
    found = la.find_runs(la.range_runs(replay_json()), tmp_path)
    assert list(found["app"]["runs"]) == ["0000"] and found["app"]["missing"] == []
    assert found["fuc"]["runs"] == {} and found["fuc"]["missing"] == ["R2_0000"]


def test_gt_pairs_and_summary_by_hand():
    rows = {"0000": [row(0, 0, 0, 10, 10, 11.0, gt=10.0), row(0, 50, 50, 60, 60, 9.0, gt=10.0),
                     row(0, 80, 80, 90, 90, 5.0, gt=None),                      # no GT object
                     row(1, 0, 0, 10, 10, float("nan"), gt=10.0),               # no phone range
                     row(1, 50, 50, 60, 60, 0.0, gt=10.0)]}                      # range 0 -> invalid
    pairs, segs = la.gt_pairs(rows)
    assert pairs == [(11.0, 10.0), (9.0, 10.0)] and segs == ["0000", "0000"]
    s = la.summarize(pairs, segs)
    assert s["abs_rel"] == pytest.approx(0.1) and s["n"] == 2 and s["n_sequences"] == 1
    assert s["bins"]["0-15"]["n"] == 2 and s["bins"]["0-15"]["abs_rel"] == pytest.approx(0.1)
    assert s["bins"][">50"] == {"abs_rel": None, "n": 0}


def test_fuc_pairs_match_by_box_and_frame():
    rows = {"0000": [row(0, 0, 0, 10, 10, 22.0), row(0, 50, 50, 60, 60, 36.0), row(1, 0, 0, 10, 10, 30.0)]}
    fuc = {"0000": [row(0, 0, 0, 10, 10, 20.0), row(0, 50, 50, 60, 60, 40.0), row(1, 100, 100, 110, 110, 30.0)]}
    pairs, segs = la.fuc_pairs(rows, fuc)
    assert pairs == [(22.0, 20.0), (36.0, 40.0)]                                # frame 1: boxes do not overlap, no pair
    s = la.summarize(pairs, segs)
    assert s["abs_rel"] == pytest.approx((2 / 20 + 4 / 40) / 2)                 # 0.1
    assert s["bins"]["15-30"]["n"] == 1 and s["bins"]["30-50"]["n"] == 1        # binned by the FUc range


def test_layer_a_per_object_flag_and_fallback():
    rows = {"app": {"0000": [row(0, 0, 0, 10, 10, 11.0, gt=10.0)]},
            "fuc": {"0000": [row(0, 0, 0, 10, 10, 10.0, gt=10.0)]}}
    out = la.layer_a(replay_json(), rows, {"v2m": "missing tracks.csv of ['R1_0000']"})
    assert out["app"]["per_object"] and out["fuc"]["per_object"] and not out["v2m"]["per_object"]
    assert out["app"]["vs_gt"]["abs_rel"] == pytest.approx(0.1)
    assert out["app"]["vs_fuc"]["abs_rel"] == pytest.approx(0.1)               # (11 vs 10)
    assert out["fuc"]["vs_fuc"]["abs_rel"] == 0.0                              # fuc against itself
    assert out["v2m"]["vs_gt"] is None and out["v2m"]["reason"].startswith("missing")
    assert out["v2m"]["replay_json"]["abs_rel"] == 0.0896                      # the registered number is still written
    assert out["app"]["replay_json"]["abs_rel_ci95"] is None                   # base variant has no bootstrap


def test_layer_a_all_fallback_when_no_rows():
    out = la.layer_a(replay_json(), {})
    assert all(not v["per_object"] for v in out.values())
    assert out["fuc"]["replay_json"]["abs_rel"] == 0.0792
