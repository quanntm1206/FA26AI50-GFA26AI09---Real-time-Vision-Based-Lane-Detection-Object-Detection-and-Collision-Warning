"""Tests of scripts/eval/phone_vs_teacher_range.py: AbsRel and distance bins computed by hand (no GPU, no images, no network)."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import phone_vs_teacher_range as pr  # noqa: E402


def row(cls, x1, y1, x2, y2, rng, column="range_m"):
    return {"cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2, column: rng}


def obj(cls, x1, y1, x2, y2, rng):
    return {"cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "range_m": rng}


# ---- pair

def test_pair_basic():
    assert pr.pair([row("car", 0, 0, 10, 10, 11.0)], [obj("car", 0, 0, 10, 10, 10.0)]) == [(11.0, 10.0)]


def test_pair_iou_below_threshold_not_paired():
    ref = [obj("car", 0, 0, 10, 10, 10.0)]
    assert pr.pair([row("car", 0, 0, 10, 4, 11.0)], ref) == []                       # IoU 0.4
    assert pr.pair([row("car", 0, 0, 10, 5, 11.0)], ref) == [(11.0, 10.0)]           # IoU exactly 0.5: paired
    assert pr.pair([row("car", 0, 0, 10, 4, 11.0)], ref, iou_thr=0.4) == [(11.0, 10.0)]
    assert pr.pair([row("car", 50, 50, 60, 60, 11.0)], ref) == []                    # disjoint


def test_pair_class_mismatch_not_paired():
    assert pr.pair([row("bus", 0, 0, 10, 10, 11.0)], [obj("car", 0, 0, 10, 10, 10.0)]) == []


@pytest.mark.parametrize("bad", [math.nan, None, 0.0, -3.0, math.inf, "x"])
def test_pair_skips_invalid_phone_range(bad):
    assert pr.pair([row("car", 0, 0, 10, 10, bad)], [obj("car", 0, 0, 10, 10, 10.0)]) == []


@pytest.mark.parametrize("bad", [math.nan, None, 0.0, -3.0, math.inf])
def test_pair_skips_invalid_ref_range(bad):
    assert pr.pair([row("car", 0, 0, 10, 10, 11.0)], [obj("car", 0, 0, 10, 10, bad)]) == []


def test_pair_missing_range_key_is_skipped():
    assert pr.pair([{"cls": "car", "x1": 0, "y1": 0, "x2": 10, "y2": 10}], [obj("car", 0, 0, 10, 10, 10.0)]) == []


def test_pair_one_to_one_highest_iou_first():
    ref = [obj("car", 0, 0, 10, 10, 10.0)]
    phone = [row("car", 0, 0, 10, 8, 99.0),    # IoU 0.8
             row("car", 0, 0, 10, 10, 11.0)]   # IoU 1.0 -> takes the reference object
    assert pr.pair(phone, ref) == [(11.0, 10.0)]


def test_pair_two_objects():
    ref = [obj("car", 0, 0, 10, 10, 10.0), obj("bus", 100, 0, 140, 40, 30.0)]
    phone = [row("bus", 100, 0, 140, 40, 33.0), row("car", 0, 0, 10, 10, 9.0)]
    # both IoU 1.0: visited in phone order
    assert pr.pair(phone, ref) == [(33.0, 30.0), (9.0, 10.0)]


def test_pair_nan_phone_box_still_takes_the_object():
    # the NaN-range box has IoU 1.0 and wins the match; the second box (IoU 0.8) is not used for the same object
    ref = [obj("car", 0, 0, 10, 10, 10.0)]
    phone = [row("car", 0, 0, 10, 8, 11.0), row("car", 0, 0, 10, 10, math.nan)]
    assert pr.pair(phone, ref) == []


def test_pair_column_option():
    phone = [{**row("car", 0, 0, 10, 10, 11.0), "v2m_m": 12.0}]
    ref = [obj("car", 0, 0, 10, 10, 10.0)]
    assert pr.pair(phone, ref) == [(11.0, 10.0)]
    assert pr.pair(phone, ref, column="v2m_m") == [(12.0, 10.0)]


def test_pair_empty():
    assert pr.pair([], [obj("car", 0, 0, 1, 1, 5.0)]) == []
    assert pr.pair([row("car", 0, 0, 1, 1, 5.0)], []) == []


# ---- abs_rel

def test_abs_rel_hand_case():
    # |11 - 10| / 10 = 0.1 and |9 - 10| / 10 = 0.1
    assert pr.abs_rel([(11, 10), (9, 10)]) == pytest.approx(0.1)


def test_abs_rel_mixed():
    # (|12 - 10| / 10 + |15 - 30| / 30) / 2 = (0.2 + 0.5) / 2
    assert pr.abs_rel([(12, 10), (15, 30)]) == pytest.approx(0.35)


def test_abs_rel_empty_is_none_and_perfect_is_zero():
    assert pr.abs_rel([]) is None
    assert pr.abs_rel([(7, 7), (30, 30)]) == 0.0


# ---- bins

def test_bins_split():
    pairs = [(11, 10),    # ref 10 -> 0-15, err 0.1
             (14, 15),    # ref 15 -> 15-30 (lower edge inclusive), err 1/15
             (24, 20),    # ref 20 -> 15-30, err 0.2
             (36, 30),    # ref 30 -> 30-50, err 0.2
             (80, 50),    # ref 50 -> >50, err 0.6
             (40, 80)]    # ref 80 -> >50, err 0.5
    b = pr.bins(pairs)
    assert list(b) == ["0-15", "15-30", "30-50", ">50"]
    assert b["0-15"]["n"] == 1 and b["0-15"]["abs_rel"] == pytest.approx(0.1)
    assert b["15-30"]["n"] == 2 and b["15-30"]["abs_rel"] == pytest.approx((1 / 15 + 0.2) / 2)
    assert b["30-50"]["n"] == 1 and b["30-50"]["abs_rel"] == pytest.approx(0.2)
    assert b[">50"]["n"] == 2 and b[">50"]["abs_rel"] == pytest.approx(0.55)
    assert sum(v["n"] for v in b.values()) == len(pairs)


def test_bins_empty_bin_is_none():
    b = pr.bins([(11, 10)])
    assert b["15-30"] == {"abs_rel": None, "n": 0}
    assert b[">50"] == {"abs_rel": None, "n": 0}
    assert all(v == {"abs_rel": None, "n": 0} for v in pr.bins([]).values())


def test_bins_custom_edges():
    b = pr.bins([(11, 10), (30, 20)], edges=(0, 12, math.inf))
    assert list(b) == ["0-12", ">12"]
    assert b["0-12"]["n"] == 1 and b[">12"]["n"] == 1
    assert b[">12"]["abs_rel"] == pytest.approx(0.5)


# ---- bootstrap

def test_bootstrap_hand_case():
    # segment A: error 0.1, segment B: error 0.3. Resamples AA -> 0.1 (p 1/4), BB -> 0.3 (p 1/4), AB -> 0.2 (p 1/2)
    lo, hi = pr.bootstrap_ci([(11, 10), (13, 10)], [0, 1], n=2000, seed=17)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.3)


def test_bootstrap_weights_by_pairs():
    # segment 0 holds 3 pairs with error 0.1, segment 1 holds 1 pair with error 0.5: AB resample = (0.3 + 0.5) / 4 = 0.2
    pairs = [(11, 10)] * 3 + [(15, 10)]
    lo, hi = pr.bootstrap_ci(pairs, [0, 0, 0, 1], n=2000, seed=17)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.5)


def test_bootstrap_deterministic_with_seed():
    pairs = [(10 + i % 4, 10) for i in range(40)]
    segs = [i // 5 for i in range(40)]
    a = pr.bootstrap_ci(pairs, segs, n=300, seed=17)
    assert a == pr.bootstrap_ci(pairs, segs, n=300, seed=17)
    assert a[0] <= a[1]
    assert 0.0 <= a[0] and a[1] <= 0.3 + 1e-9  # every pair error is between 0 and 0.3


def test_bootstrap_one_segment_collapses_to_point_estimate():
    pairs = [(11, 10), (9, 10), (20, 10)]
    lo, hi = pr.bootstrap_ci(pairs, [4, 4, 4], n=50)
    assert lo == pytest.approx(pr.abs_rel(pairs)) and hi == pytest.approx(pr.abs_rel(pairs))


def test_bootstrap_empty_and_length_mismatch():
    assert pr.bootstrap_ci([], [], n=10) == (None, None)
    with pytest.raises(ValueError):
        pr.bootstrap_ci([(11, 10)], [0, 1], n=10)


# ---- CLI: a73 mode

TRACKS_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"


def _tr(ms, cls, x1, y1, x2, y2, rng, v2m="", predicted=0):
    return f"1,0,{ms},1,{cls},0.9,{x1},{y1},{x2},{y2},{rng},{v2m},,,0,,{predicted}\n"


def _write_inputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "tracks.csv").write_text(
        TRACKS_HEADER
        + _tr(0, "car", 10, 10, 110, 110, 11.0, 12.0)                       # pair (11, 10)
        + _tr(0, "car", 300, 300, 400, 400, 9.0, 8.0)                       # pair (9, 10)
        + _tr(0, "bus", 600, 100, 700, 200, "", "", )                       # empty range: matched, no pair
        + _tr(0, "car", 10, 10, 110, 110, 99.0, 99.0, predicted=1)          # predicted row: ignored
        + _tr(0, "person", 200, 200, 230, 260, 5.0)                         # unmapped class
        + _tr(2000, "car", 0, 0, 50, 50, 5.0)                               # not a reference frame
        + _tr(61000, "truck", 0, 0, 100, 100, 20.0, 25.0),                  # pair (20, 30), second segment
        encoding="utf-8")
    (run / "lanes.csv").write_text("t_ns,video_ms,img_w,img_h\n1,0,960,544\n", encoding="utf-8")
    ref = {"frames": [
        {"video_ms": 0, "img_w": 960, "img_h": 544, "objects": [
            obj("car", 10, 10, 110, 110, 10.0), obj("car", 300, 300, 400, 400, 10.0), obj("bus", 600, 100, 700, 200, 40.0),
            obj("car", 800, 400, 850, 450, None)]},   # no range in the reference
        {"video_ms": 1000, "img_w": 960, "img_h": 544, "objects": [obj("car", 0, 0, 10, 10, 5.0)]},   # phone has no rows here
        {"video_ms": 61000, "img_w": 960, "img_h": 544, "objects": [obj("truck", 0, 0, 100, 100, 30.0), obj("traffic light", 0, 0, 5, 5, 9.0)]},
    ]}
    rpath = tmp_path / "ref.json"
    rpath.write_text(json.dumps(ref), encoding="utf-8")
    return run, rpath


def test_main_a73(tmp_path, capsys):
    run, rpath = _write_inputs(tmp_path)
    out = tmp_path / "res" / "range.json"
    assert pr.main(["a73", "--run", str(run), "--ref-json", str(rpath), "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    res = json.loads(out.read_text(encoding="utf-8"))
    # pairs (11, 10), (9, 10), (20, 30): errors 0.1, 0.1, 1/3
    assert res["n_pairs"] == 3
    assert res["abs_rel"] == printed["abs_rel"] == pytest.approx((0.2 + 1 / 3) / 3)
    assert res["bins"]["0-15"]["n"] == 2 and res["bins"]["0-15"]["abs_rel"] == pytest.approx(0.1)
    assert res["bins"]["30-50"]["n"] == 1 and res["bins"]["30-50"]["abs_rel"] == pytest.approx(1 / 3)  # ref 30 -> [30, 50)
    assert res["bins"]["15-30"] == {"abs_rel": None, "n": 0}
    assert res["frames_used"] == 3
    assert res["frames_without_phone_rows"] == 1
    assert res["phone_boxes"] == 4            # car, car, bus, truck (person unmapped, predicted row ignored)
    assert res["ref_objects"] == 6            # the traffic light is unmapped
    assert res["ref_objects_with_range"] == 5
    assert res["boxes_matched"] == 4
    assert res["matched_without_valid_range"] == 1
    assert res["unmapped_phone_classes"] == {"person": 1}
    assert res["unmapped_ref_classes"] == {"traffic light": 1}
    assert res["n_segments_with_pairs"] == 2
    p = res["params"]
    assert p["bootstrap_seed"] == 17 and p["bootstrap_n"] == 2000 and p["column"] == "range_m" and p["iou_thr"] == 0.5
    lo, hi = res["abs_rel_ci95"]
    assert lo == pytest.approx(0.1) and hi == pytest.approx(1 / 3)   # two segments: AA 0.1, BB 1/3
    assert out.read_text(encoding="utf-8").startswith("{\n \"params\"")  # indent 1


def test_main_a73_v2m_column(tmp_path):
    run, rpath = _write_inputs(tmp_path)
    out = tmp_path / "v2m.json"
    pr.main(["a73", "--run", str(run), "--ref-json", str(rpath), "--out", str(out), "--column", "v2m_m"])
    res = json.loads(out.read_text(encoding="utf-8"))
    # v2m_m: (12, 10), (8, 10), (25, 30) -> errors 0.2, 0.2, 1/6; the bus has an empty v2m_m
    assert res["n_pairs"] == 3
    assert res["abs_rel"] == pytest.approx((0.4 + 1 / 6) / 3)
    assert res["params"]["column"] == "v2m_m"


def test_a73_rejects_size_mismatch(tmp_path):
    run, rpath = _write_inputs(tmp_path)
    (run / "lanes.csv").write_text("t_ns,video_ms,img_w,img_h\n1,0,640,360\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        pr.main(["a73", "--run", str(run), "--ref-json", str(rpath), "--out", str(tmp_path / "o.json")])


def test_a73_rejects_empty_reference(tmp_path):
    run, _ = _write_inputs(tmp_path)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"frames": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        pr.main(["a73", "--run", str(run), "--ref-json", str(empty), "--out", str(tmp_path / "o.json")])


def test_a73_no_pairs_gives_none(tmp_path):
    run, _ = _write_inputs(tmp_path)
    ref = tmp_path / "far.json"
    ref.write_text(json.dumps({"frames": [{"video_ms": 0, "objects": [obj("car", 900, 500, 950, 540, 10.0)]}]}), encoding="utf-8")
    out = tmp_path / "o.json"
    pr.main(["a73", "--run", str(run), "--ref-json", str(ref), "--out", str(out)])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["n_pairs"] == 0 and res["abs_rel"] is None and res["abs_rel_ci95"] == [None, None]


def test_read_phone_rows_exact_video_ms(tmp_path):
    p = tmp_path / "tracks.csv"
    p.write_text(TRACKS_HEADER + _tr(1000, "car", 0, 0, 1, 1, 5.0) + _tr(1001, "car", 0, 0, 1, 1, 6.0)
                 + _tr("1000.0", "bus", 0, 0, 1, 1, "") + _tr(1000, "car", 0, 0, 1, 1, 7.0, predicted=1), encoding="utf-8")
    got = pr.read_phone_rows(p, [1000])
    assert sorted(got) == [1000]
    assert [r["cls"] for r in got[1000]] == ["car", "bus"]
    assert got[1000][0]["range_m"] == 5.0 and math.isnan(got[1000][1]["range_m"])


def test_cli_arguments(tmp_path):
    out = str(tmp_path / "o.json")
    with pytest.raises(SystemExit):
        pr.main([])                                               # mode is required
    with pytest.raises(SystemExit):
        pr.main(["a73", "--run", "r", "--out", out])              # --ref-json is required
    with pytest.raises(SystemExit):
        pr.main(["a73", "--run", "r", "--ref-json", "j", "--out", out, "--column", "ttc_s"])


def test_parser_defaults():
    a = pr.build_parser().parse_args(["a73", "--run", "r", "--ref-json", "j", "--out", "o.json"])
    assert a.column == "range_m" and a.mode == "a73"
