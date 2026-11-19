"""Tests of scripts/eval/phone_vs_teacher_object.py: metrics computed by hand on synthetic boxes (no GPU, no images, no network)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import phone_vs_teacher_object as pt  # noqa: E402

CLASSES = pt.CLASSES


def box(cls, x1, y1, x2, y2, conf=1.0):
    return {"cls": cls, "conf": conf, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


# ---- iou

def test_iou_hand_cases():
    assert pt.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert pt.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # inter 5x10 = 50, union 100 + 100 - 50 = 150
    assert pt.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    # box contained in another: 50 / 100
    assert pt.iou((0, 0, 10, 10), (0, 0, 10, 5)) == pytest.approx(0.5)


def test_iou_touching_and_degenerate():
    assert pt.iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    assert pt.iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0


# ---- match

def test_match_threshold_is_inclusive():
    gt = [box("car", 0, 0, 10, 10)]
    assert pt.match([box("car", 0, 0, 10, 5, 0.9)], gt) == [(0, 0)]  # IoU exactly 0.5
    assert pt.match([box("car", 0, 0, 10, 4, 0.9)], gt) == []  # IoU 0.4


def test_match_class_mismatch_never_matches():
    gt = [box("car", 0, 0, 10, 10)]
    assert pt.match([box("bus", 0, 0, 10, 10, 0.99)], gt) == []
    assert pt.match([box("truck", 0, 0, 10, 10, 0.99)], [box("bus", 0, 0, 10, 10)]) == []


def test_match_higher_conf_wins_even_with_lower_iou():
    gt = [box("car", 0, 0, 10, 10)]
    pred = [box("car", 0, 0, 10, 10, 0.5),    # IoU 1.0, conf 0.5
            box("car", 0, 0, 10, 8, 0.9)]     # IoU 0.8, conf 0.9 -> visited first
    assert pt.match(pred, gt) == [(1, 0)]


def test_match_each_gt_used_once_and_takes_free_gt():
    gt = [box("car", 0, 0, 10, 10), box("car", 100, 0, 110, 10)]
    pred = [box("car", 0, 0, 10, 10, 0.9), box("car", 0, 0, 10, 10, 0.8), box("car", 100, 0, 110, 10, 0.7)]
    assert pt.match(pred, gt) == [(0, 0), (2, 1)]


def test_match_empty():
    assert pt.match([], [box("car", 0, 0, 1, 1)]) == []
    assert pt.match([box("car", 0, 0, 1, 1, 0.5)], []) == []


# ---- ap50

def test_ap50_perfect_match_is_one():
    gts = [[box("car", 0, 0, 10, 10)], [box("car", 50, 50, 80, 90)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9)], [box("car", 50, 50, 80, 90, 0.8)]]
    assert pt.ap50(preds, gts, "car") == pytest.approx(1.0)


def test_ap50_fp_above_tp_is_half():
    # 1 gt. Sorted by conf: FP (0.9), TP (0.8).
    # cumulative TP = [0, 1], FP = [1, 1] -> recall [0, 1], precision [0, 1/2].
    # all-point AP = (1 - 0) * 1/2 = 0.5
    gts = [[box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 100, 100, 120, 120, 0.9), box("car", 0, 0, 10, 10, 0.8)]]
    assert pt.ap50(preds, gts, "car") == pytest.approx(0.5)


def test_ap50_fp_below_tp_does_not_hurt():
    # TP (0.9), FP (0.8): recall [1, 1], precision [1, 1/2]; envelope at recall 1 is 1 -> AP 1.0
    gts = [[box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9), box("car", 100, 100, 120, 120, 0.8)]]
    assert pt.ap50(preds, gts, "car") == pytest.approx(1.0)


def test_ap50_gt_counts_once():
    # two predictions on the same gt: second is a FP. TP (0.9), FP (0.8) -> AP 1.0, but recall never exceeds 1
    gts = [[box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9), box("car", 0, 0, 10, 10, 0.8)]]
    assert pt.ap50(preds, gts, "car") == pytest.approx(1.0)


def test_ap50_sorted_over_all_frames():
    # frame 0: FP conf 0.9; frame 1: TP conf 0.8; 1 gt in total -> same as the single-frame FP-above-TP case
    gts = [[], [box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9)], [box("car", 0, 0, 10, 10, 0.8)]]
    # frame 0 has no gt, so its prediction is a FP; frame 1 prediction is a TP
    assert pt.ap50(preds, gts, "car") == pytest.approx(0.5)


def test_ap50_half_recall():
    # 2 gts in two frames, only one found: recall max 0.5, precision 1 -> AP 0.5
    gts = [[box("car", 0, 0, 10, 10)], [box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9)], []]
    assert pt.ap50(preds, gts, "car") == pytest.approx(0.5)


def test_ap50_none_without_gt_and_zero_without_preds():
    assert pt.ap50([[box("car", 0, 0, 1, 1, 0.9)]], [[]], "car") is None
    assert pt.ap50([[]], [[box("car", 0, 0, 10, 10)]], "car") == 0.0


def test_ap50_class_mismatch_gives_zero():
    gts = [[box("car", 0, 0, 10, 10)]]
    preds = [[box("bus", 0, 0, 10, 10, 0.9)]]
    assert pt.ap50(preds, gts, "car") == 0.0
    assert pt.ap50(preds, gts, "bus") is None


def test_ap50_dict_frames_are_paired_by_key():
    gts = {"a": [box("car", 0, 0, 10, 10)]}
    preds = {"a": [box("car", 0, 0, 10, 10, 0.9)], "b": [box("car", 5, 5, 9, 9, 0.95)]}  # "b" has no gt: FP above the TP
    assert pt.ap50(preds, gts, "car") == pytest.approx(0.5)


def test_aligned_length_mismatch_raises():
    with pytest.raises(ValueError):
        pt.ap50([[]], [[], []], "car")


def test_voc_ap_weights_equal_expanded_entries():
    # entries FP(0.9) x1, TP(0.8) x2, n_gt 2 == FP, TP, TP: precision [0, 1/2, 2/3], recall [0, 1/2, 1] -> AP 2/3
    w = pt._voc_ap(np.array([0.9, 0.8]), np.array([0.0, 1.0]), np.array([1.0, 2.0]), 2)
    e = pt._voc_ap(np.array([0.9, 0.8, 0.8]), np.array([0.0, 1.0, 1.0]), np.ones(3), 2)
    assert w == pytest.approx(2 / 3)
    assert e == pytest.approx(2 / 3)


# ---- summarize

def _hand_frame():
    gts = [box("car", 0, 0, 100, 100),        # A: h = 100 (>96)
           box("car", 200, 0, 250, 40),       # B: h = 40 (32-96)
           box("bus", 0, 200, 50, 220)]       # C: h = 20 (<32)
    preds = [box("car", 0, 0, 100, 100, 0.9),         # TP on A
             box("car", 500, 500, 600, 600, 0.8),     # FP
             box("car", 200, 0, 250, 40, 0.2),        # TP on B, below conf_op
             box("car", 0, 200, 50, 220, 0.7)]        # car prediction on the bus box: FP for car
    return [preds], [gts]


def test_summarize_hand_case():
    preds, gts = _hand_frame()
    s = pt.summarize(preds, gts, ["car", "bus"], conf_op=0.30)
    # car: by conf 0.9 TP, 0.8 FP, 0.7 FP, 0.2 TP; n_gt 2 -> recall [.5, .5, .5, 1], precision [1, 1/2, 1/3, 1/2]
    # envelope 1, 1/2.. -> AP = 0.5 * 1 + 0.5 * 0.5 = 0.75; bus has a gt and no bus prediction -> AP 0
    assert s["AP50"]["car"] == pytest.approx(0.75)
    assert s["AP50"]["bus"] == 0.0
    assert s["mAP50"] == pytest.approx(0.375)
    assert s["n_gt"] == {"car": 2, "bus": 1}
    # conf >= 0.30: car predictions 0.9, 0.8, 0.7 -> 3, of which 1 TP; P = 1/3, R = 1/2. bus: no predictions
    assert s["P"]["car"] == pytest.approx(1 / 3)
    assert s["R"]["car"] == pytest.approx(0.5)
    assert s["P"]["bus"] is None
    assert s["R"]["bus"] == 0.0
    assert s["P_all"] == pytest.approx(1 / 3)
    assert s["R_all"] == pytest.approx(1 / 3)
    # height bins: A hit, B matched only below conf_op, C missed
    hb = s["height_bins"]
    assert hb[">96"] == {"n_gt": 1, "recall": 1.0}
    assert hb["32-96"] == {"n_gt": 1, "recall": 0.0}
    assert hb["<32"] == {"n_gt": 1, "recall": 0.0}


def test_summarize_perfect_and_classes_without_gt():
    gts = [[box("car", 0, 0, 10, 10), box("bus", 20, 20, 60, 60)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9), box("bus", 20, 20, 60, 60, 0.6)]]
    s = pt.summarize(preds, gts, CLASSES)
    assert s["mAP50"] == pytest.approx(1.0)
    assert s["AP50"]["car"] == pytest.approx(1.0)
    assert s["AP50"]["rider"] is None  # no gt: not averaged
    assert s["R"]["rider"] is None
    assert s["P_all"] == 1.0 and s["R_all"] == 1.0
    assert s["n_gt"]["rider"] == 0


def test_summarize_no_gt_at_all():
    s = pt.summarize([[box("car", 0, 0, 1, 1, 0.9)]], [[]], CLASSES)
    assert s["mAP50"] is None
    assert s["R_all"] is None
    assert s["P_all"] == 0.0
    assert all(v["recall"] is None for v in s["height_bins"].values())


def test_summarize_ignores_classes_outside_the_list():
    gts = [[box("car", 0, 0, 10, 10), box("bus", 20, 20, 60, 60)]]
    preds = [[box("car", 0, 0, 10, 10, 0.9)]]
    s = pt.summarize(preds, gts, ["car"])
    assert s["mAP50"] == pytest.approx(1.0)
    assert "bus" not in s["n_gt"]


def test_summarize_conf_op_threshold_is_inclusive():
    gts = [[box("car", 0, 0, 10, 10)]]
    preds = [[box("car", 0, 0, 10, 10, 0.3)]]
    s = pt.summarize(preds, gts, ["car"], conf_op=0.3)
    assert s["R"]["car"] == 1.0 and s["P"]["car"] == 1.0
    assert pt.summarize(preds, gts, ["car"], conf_op=0.31)["R"]["car"] == 0.0


@pytest.mark.parametrize("h, bin_name", [(31.9, "<32"), (32.0, "32-96"), (96.0, "32-96"), (96.1, ">96")])
def test_height_bin_edges(h, bin_name):
    gts = [[box("car", 0, 0, 10, h)]]
    preds = [[box("car", 0, 0, 10, h, 0.9)]]
    s = pt.summarize(preds, gts, ["car"])
    assert s["height_bins"][bin_name] == {"n_gt": 1, "recall": 1.0}
    others = [b for b in pt.HEIGHT_BINS if b != bin_name]
    assert all(s["height_bins"][b]["n_gt"] == 0 for b in others)


# ---- segments

def test_segments():
    assert pt.segments([0, 59999, 60000, 125000]) == [0, 0, 1, 2]
    assert pt.segments([0, 500, 1000, 1500], seg_ms=1000) == [0, 0, 1, 1]
    assert pt.segments([]) == []


# ---- bootstrap

def _ab_frames():
    # segment 0: one car found; segment 1: one car missed
    return [([box("car", 0, 0, 10, 10, 0.9)], [box("car", 0, 0, 10, 10)]),
            ([], [box("car", 0, 0, 10, 10)])]


def test_bootstrap_hand_case():
    # two segments, resample with replacement: AA -> AP 1 (p 1/4), BB -> AP 0 (p 1/4), AB -> recall 1/2, precision 1 -> AP 0.5
    lo, hi = pt.bootstrap_ci(lambda t: t, _ab_frames(), [0, 1], n=2000, seed=17)
    assert (lo, hi) == (0.0, 1.0)


def test_bootstrap_deterministic_with_seed():
    frames = [([box("car", 0, 0, 10, 10, 0.5 + 0.01 * i)] if i % 3 else [box("car", 90, 90, 99, 99, 0.7)],
               [box("car", 0, 0, 10, 10)]) for i in range(30)]
    segs = [i // 5 for i in range(30)]
    a = pt.bootstrap_ci(lambda t: t, frames, segs, n=300, seed=17)
    b = pt.bootstrap_ci(lambda t: t, frames, segs, n=300, seed=17)
    assert a == b
    assert a[0] <= a[1]
    assert 0.0 <= a[0] and a[1] <= 1.0


def test_bootstrap_perfect_data_has_degenerate_ci():
    frames = [([box("car", 0, 0, 10, 10, 0.9)], [box("car", 0, 0, 10, 10)]) for _ in range(6)]
    lo, hi = pt.bootstrap_ci(lambda t: t, frames, [0, 0, 1, 1, 2, 2], n=100)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_bootstrap_uses_per_frame_fn_and_validates_lengths():
    frames = [{"p": [box("car", 0, 0, 10, 10, 0.9)], "g": [box("car", 0, 0, 10, 10)]}] * 2
    fn = lambda f: (f["p"], f["g"])  # noqa: E731
    lo, hi = pt.bootstrap_ci(fn, frames, [0, 1], n=50)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pt.bootstrap_ci(fn, frames, [0], n=50)


def test_bootstrap_nothing_to_resample():
    assert pt.bootstrap_ci(lambda t: t, [], [], n=10) == (None, None)
    assert pt.bootstrap_ci(lambda t: t, [([box("car", 0, 0, 1, 1, 0.9)], [])], [0], n=10) == (None, None)


def test_bootstrap_matches_summarize_when_every_segment_drawn_once():
    # with one segment the only resample is the data itself, so the CI collapses to the point estimate
    frames = [([box("car", 100, 100, 120, 120, 0.9), box("car", 0, 0, 10, 10, 0.8)], [box("car", 0, 0, 10, 10)])]
    s = pt.summarize([frames[0][0]], [frames[0][1]], ["car"])
    lo, hi = pt.bootstrap_ci(lambda t: t, frames, [0], n=20, classes=["car"])
    assert lo == pytest.approx(s["mAP50"]) and hi == pytest.approx(s["mAP50"]) and lo == pytest.approx(0.5)


# ---- class mapping

def test_map_boxes_counts_unmapped():
    from collections import Counter
    un = Counter()
    out = pt.map_boxes([box("Car", 0, 0, 1, 1, 0.5), box("person", 0, 0, 1, 1, 0.5), box("person", 0, 0, 1, 1, 0.4),
                        box(" bus ", 0, 0, 1, 1, 0.6)], un)
    assert [b["cls"] for b in out] == ["car", "bus"]
    assert un == {"person": 2}


# ---- CLI: clip mode

TRACKS_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"


def _row(ms, cls, conf, x1, y1, x2, y2, predicted=0):
    return f"1,0,{ms},1,{cls},{conf},{x1},{y1},{x2},{y2},,,,,0,,{predicted}\n"


def _write_clip_inputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "tracks.csv").write_text(
        TRACKS_HEADER
        + _row(0, "car", 0.9, 10, 10, 110, 110)
        + _row(0, "car", 0.9, 400, 400, 500, 500, predicted=1)   # predicted row: ignored
        + _row(0, "person", 0.8, 200, 200, 230, 260)             # unmapped class
        + _row(2000, "bus", 0.7, 0, 0, 50, 50),                   # frame 2000 is not a teacher frame: unused
        encoding="utf-8")
    (run / "lanes.csv").write_text("t_ns,video_ms,img_w,img_h\n1,0,960,544\n", encoding="utf-8")
    teacher = {"params": {}, "frames": [
        {"video_ms": 0, "img_w": 960, "img_h": 544,
         "boxes": [box("car", 10.0, 10.0, 110.0, 110.0, 0.9), box("truck", 300, 300, 400, 400, 0.4)]},   # truck below 0.5
        {"video_ms": 1000, "img_w": 960, "img_h": 544, "boxes": [box("bus", 0, 0, 100, 100, 0.8)]},
        {"video_ms": 61000, "img_w": 960, "img_h": 544, "boxes": []},
    ]}
    tpath = tmp_path / "teacher.json"
    tpath.write_text(json.dumps(teacher), encoding="utf-8")
    return run, tpath


def test_main_clip_mode(tmp_path, capsys):
    run, tpath = _write_clip_inputs(tmp_path)
    out = tmp_path / "res" / "fid.json"
    assert pt.main(["--run", str(run), "--teacher", str(tpath), "--out", str(out)]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    printed = json.loads(line)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert printed["mAP50"] == res["summary"]["mAP50"] == pytest.approx(0.5)  # car AP 1.0, bus AP 0.0 (phone has no row at 1000)
    assert res["summary"]["AP50"]["car"] == pytest.approx(1.0)
    assert res["summary"]["AP50"]["bus"] == 0.0
    assert res["summary"]["AP50"]["truck"] is None  # the 0.4 truck is not pseudo-GT
    assert res["summary"]["n_gt"]["car"] == 1 and res["summary"]["n_gt"]["bus"] == 1
    assert res["frames_used"] == 3
    assert res["frames_without_phone_rows"] == 2
    assert res["pseudo_gt_boxes"] == 2
    assert res["unmapped_phone_classes"] == {"person": 1}
    assert res["params"]["bootstrap_seed"] == 17 and res["params"]["bootstrap_n"] == 2000
    assert res["params"]["teacher_conf"] == 0.5
    assert res["n_segments"] == 2  # video_ms 0 and 1000 -> segment 0; 61000 -> segment 1
    lo, hi = res["mAP50_ci95"]
    assert lo <= hi
    assert (tmp_path / "res" / "fid.json").read_text(encoding="utf-8").startswith("{\n \"params\"")  # indent 1


def test_main_clip_teacher_conf_option(tmp_path):
    run, tpath = _write_clip_inputs(tmp_path)
    out = tmp_path / "fid.json"
    pt.main(["--run", str(run), "--teacher", str(tpath), "--out", str(out), "--teacher-conf", "0.3"])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["pseudo_gt_boxes"] == 3
    assert res["summary"]["n_gt"]["truck"] == 1


def test_clip_mode_rejects_size_mismatch(tmp_path):
    run, tpath = _write_clip_inputs(tmp_path)
    (run / "lanes.csv").write_text("t_ns,video_ms,img_w,img_h\n1,0,640,360\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        pt.main(["--run", str(run), "--teacher", str(tpath), "--out", str(tmp_path / "o.json")])


def test_read_phone_detections_exact_video_ms(tmp_path):
    p = tmp_path / "tracks.csv"
    p.write_text(TRACKS_HEADER + _row(1000, "car", 0.9, 0, 0, 1, 1) + _row(1001, "car", 0.9, 0, 0, 1, 1)
                 + _row("1000.0", "bus", 0.5, 0, 0, 1, 1) + _row(1000, "car", 0.9, 0, 0, 1, 1, predicted=1), encoding="utf-8")
    got = pt.read_phone_detections(p, [1000])
    assert sorted(got) == [1000]
    assert [b["cls"] for b in got[1000]] == ["car", "bus"]


# ---- CLI: images mode

def _write_images(path, images):
    path.write_text(json.dumps({"params": {}, "images": images}), encoding="utf-8")


def test_main_images_mode(tmp_path):
    gt = tmp_path / "gt.json"
    pred = tmp_path / "pred.json"
    _write_images(gt, [
        {"path": "a.jpg", "w": 100, "h": 100, "boxes": [box("car", 0, 0, 50, 50, 1.0)]},
        {"path": "b.jpg", "w": 100, "h": 100, "boxes": [box("bus", 10, 10, 90, 90, 1.0), box("traffic light", 0, 0, 5, 5)]},
    ])
    _write_images(pred, [
        {"path": "b.jpg", "w": 100, "h": 100, "boxes": [box("person", 0, 0, 5, 5, 0.9)]},
        {"path": "a.jpg", "w": 100, "h": 100, "boxes": [box("car", 0, 0, 50, 50, 0.9)]},
        {"path": "c.jpg", "w": 100, "h": 100, "boxes": []},
    ])
    out = tmp_path / "fid.json"
    assert pt.main(["--pred-json", str(pred), "--gt-json", str(gt), "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["summary"]["mAP50"] == pytest.approx(0.5)  # car 1.0, bus 0.0
    assert res["images_used"] == 2
    assert res["pred_images_not_in_gt"] == 1
    assert res["unmapped_phone_classes"] == {"person": 1}
    assert res["unmapped_gt_classes"] == {"traffic light": 1}
    assert res["params"]["bootstrap_unit"] == "image"
    lo, hi = res["mAP50_ci95"]
    # two images: {a: car AP 1}, {b: bus AP 0}; resampling gives mAP in {1, 0.5, 0} -> CI spans 0 to 1
    assert (lo, hi) == (0.0, 1.0)


def test_images_mode_fails_when_prediction_missing(tmp_path):
    gt = tmp_path / "gt.json"
    pred = tmp_path / "pred.json"
    _write_images(gt, [{"path": "a.jpg", "w": 10, "h": 10, "boxes": []}])
    _write_images(pred, [])
    with pytest.raises(SystemExit):
        pt.main(["--pred-json", str(pred), "--gt-json", str(gt), "--out", str(tmp_path / "o.json")])


def test_cli_mode_arguments(tmp_path):
    out = str(tmp_path / "o.json")
    with pytest.raises(SystemExit):
        pt.main(["--out", out])
    with pytest.raises(SystemExit):
        pt.main(["--run", "r", "--out", out])
    with pytest.raises(SystemExit):
        pt.main(["--run", "r", "--teacher", "t.json", "--pred-json", "p", "--gt-json", "g", "--out", out])
    with pytest.raises(SystemExit):
        pt.main(["--pred-json", "p", "--out", out])


def test_parser_defaults():
    a = pt.build_parser().parse_args(["--run", "r", "--teacher", "t.json", "--out", "o.json"])
    assert a.teacher_conf == 0.5
