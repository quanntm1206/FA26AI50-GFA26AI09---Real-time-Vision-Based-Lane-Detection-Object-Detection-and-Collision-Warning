"""Tests of the AdasTest PC scripts (app_test_protocol_v1): scoring maths on hand-made rows, summary flags, parity on golden."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import app_test_summarize as ats  # noqa: E402
import depth_ttc_parity as dtp  # noqa: E402
import kitti_replay_score as krs  # noqa: E402

GOLDEN = ROOT / "apps/android/app/src/testProto/resources/depth_ttc_golden.json"


def rows(**cols):
    n = len(next(iter(cols.values())))
    base = {"track_id": ["1"] * n, "frame": list(range(n)), "gt_type": ["Car"] * n, "X": [0.0] * n,
            "z_near": [np.nan] * n, "ttc_near": [np.nan] * n, "range_m": [np.nan] * n, "ttc_s": [np.nan] * n, "level": [0] * n, "is_lead": [1] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_distance_metrics_by_hand():
    r = rows(z_near=[10.0, 20.0, 30.0, 50.0], range_m=[11.0, 19.0, 30.0, 40.0])
    d = krs.metrics(r, n_gt_ttc=0, minutes=1.0, warn=2.7, max_ttc=10.0)["distance"]
    assert d["n"] == 4
    assert d["abs_rel"] == pytest.approx((0.1 + 0.05 + 0.0 + 0.2) / 4)
    assert d["delta10"] == pytest.approx(0.5)            # 0.05 and 0.0 are < 10 %; 0.1 is not
    assert d["bias"] == pytest.approx((0.1 - 0.05 + 0.0 - 0.2) / 4)
    assert d["by_bin"]["0-20"] == pytest.approx(0.1)
    assert d["by_bin"]["40-inf"] == pytest.approx(0.2)


def test_ttc_and_fcw_by_hand():
    # frames 0-3 GT warning in path (TTC 2.0); phone warns on frames 2-3 only; frame 4-5 GT safe, phone warns on 5 (false)
    r = rows(ttc_near=[2.0, 2.0, 2.0, 2.0, 8.0, 8.0], ttc_s=[3.0, 3.0, 2.5, 1.5, 9.0, 2.0], level=[0, 0, 1, 2, 0, 1])
    m = krs.metrics(r, n_gt_ttc=6, minutes=0.5, warn=2.7, max_ttc=10.0)
    assert m["ttc"]["mae_s"] == pytest.approx((1 + 1 + 0.5 + 0.5 + 1 + 6) / 6)
    assert m["ttc"]["coverage"] == pytest.approx(1.0)
    f = m["fcw"]
    assert (f["tp"], f["pred_pos"], f["gt_pos"]) == (2, 3, 4)
    assert f["precision"] == pytest.approx(2 / 3) and f["recall"] == pytest.approx(0.5)
    assert f["false_warnings_per_min"] == pytest.approx(1 / 0.5)   # one rising edge (frame 5) not on a GT warning
    assert f["level_changes_per_track"] == pytest.approx(4)        # 0->1->2->0->1


def test_fcw_counts_only_the_lead():
    # spec: "FCW xe dẫn đầu trong hành lang" - a warning on a non-lead track is neither a TP nor a false warning
    r = rows(track_id=["1", "1", "2", "2"], frame=[0, 1, 0, 1], ttc_near=[2.0, 2.0, 8.0, 8.0], ttc_s=[2.0, 2.0, 2.0, 2.0],
             level=[1, 1, 1, 1], is_lead=[1, 1, 0, 0])
    f = krs.metrics(r, n_gt_ttc=4, minutes=1.0, warn=2.7, max_ttc=10.0)["fcw"]
    assert (f["tp"], f["pred_pos"], f["gt_pos"]) == (2, 2, 2)
    assert f["precision"] == pytest.approx(1.0) and f["recall"] == pytest.approx(1.0)
    assert f["false_warnings_per_min"] == pytest.approx(0.0)


def test_bootstrap_identical_variant_has_zero_difference():
    per = {s: rows(z_near=[10.0, 20.0], range_m=[11.0, 18.0]) for s in ("a", "b", "c")}
    b = krs.bootstrap(per, per, max_ttc=10.0, kind="range")
    assert b["n_seq"] == 3 and b["diff_vs_base_ci95"] == [0.0, 0.0]


def test_decide_replaces_only_when_ci_better_and_recall_kept():
    def var(kind, ci, recall, absrel):
        return {"kind": kind, "boot": {"range": {"diff_vs_base_ci95": ci}},
                "metrics": {"distance": {"abs_rel": absrel}, "ttc": {"mae_s": None}, "fcw": {"recall": recall}}}
    vs = {"base": var("base", None, 0.8, 0.10), "good": var("range", [-0.03, -0.01], 0.75, 0.08),
          "lowrecall": var("range", [-0.05, -0.02], 0.6, 0.06), "overlap": var("range", [-0.02, 0.01], 0.9, 0.09)}
    d = krs.decide(vs, "base", "range")
    assert d["chosen"] == "good"
    assert d["verdict"]["lowrecall"]["fcw_recall_ok"] is False
    assert d["verdict"]["overlap"]["ci_entirely_better"] is False


def test_summary_flags(tmp_path):
    def run(name, settings, head, done=True, summary=None):
        d = tmp_path / "groupA" / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"settings": settings}))
        (d / "headless.json").write_text(json.dumps(head))
        if summary is not None:
            (d / "summary.json").write_text(json.dumps(summary))
        if done:
            (d / "DONE").write_text("ok")
        return d
    ok = ats.run_record(run("ok", {"usb_powered": False}, {"lane_model": "clrnet800_rfs"}, summary={"fps_5_20min": 4.0}))
    usb = ats.run_record(run("usb", {"usb_powered": True}, {"lane_model": "clrnet800_rfs"}, summary={}))
    cpu = ats.run_record(run("cpu", {}, {"lane_model": "ufldv2s800_gpu"}, summary={"lane_backend": "xnnpack4"}))
    inc = ats.run_record(run("inc", {}, {"lane": "off"}, done=False))
    assert ok["valid"] and ok["lane"] == "clrnet800_rfs"
    assert usb["flags"] == ["powered"]
    assert cpu["flags"] == ["lane_not_gpu"]
    assert inc["flags"] == ["incomplete"] and inc["lane"] == "off"
    agg = ats.aggregate([ok, usb])
    (c,) = agg.values()
    assert c["n_valid"] == 1 and c["mean_valid"]["fps_5_20min"] == pytest.approx(4.0)


def test_thermal_times_use_the_clock_offset(tmp_path):
    # metrics on nanoTime starting at 1_000 s; thermal on elapsedRealtime = nanoTime + 300_000 s
    (tmp_path / "metrics.csv").write_text("t_ns,frame_id\n1000000000000,1\n")
    off = 300_000 * 10**9
    rows = ["t_ns,thermal_status", f"{1000 * 10**9 + off},NONE", f"{1100 * 10**9 + off},MODERATE", f"{1500 * 10**9 + off},SEVERE"]
    (tmp_path / "thermal.csv").write_text("\n".join(rows) + "\n")
    rj = {"clock_nano_time_ns": 5 * 10**9, "clock_elapsed_realtime_ns": 5 * 10**9 + off}
    assert ats.thermal_times(tmp_path, rj) == (pytest.approx(100.0), pytest.approx(500.0))


def test_stride_maps_to_source_frames():
    # app_fps_protocol_v1 amendment 1: clip kitti_<seq>_s<N>.mp4 keeps pts = k * N / 10 s, so video_ms -> KITTI frame is unchanged
    assert krs.seq_and_stride("kitti_0007.mp4") == ("0007", 1)
    assert krs.seq_and_stride("kitti_0007_s3.mp4") == ("0007", 3)
    tr = pd.DataFrame({"video_ms": [0, 200, 400], "track_id": ["1"] * 3, "x1": [0.0] * 3, "y1": [0.0] * 3, "x2": [1.0] * 3, "y2": [1.0] * 3})
    gt = pd.DataFrame({"frame": [0], "ok": [True], "x1": [0.0], "y1": [0.0], "x2": [1.0], "y2": [1.0], "track_id": [9], "type": ["Car"],
                       "X": [0.0], "z_near": [10.0], "ttc_near": [2.0]})
    rows = krs.match_run(gt, tr, lambda g, d, iou: ([0], None), 0.5, fps=10.0)
    assert sorted(rows.frame.tolist()) == [0, 2, 4]          # stride-2 clip frames 0, 1, 2 = KITTI frames 0, 2, 4


def test_first_warning_delay_by_hand():
    # GT lead warning starts at frame 10 (1.0 s); the phone's first lead warning on that GT object is frame 14 -> 0.4 s;
    # a second GT event (object 8) is never warned -> missed
    n = 20
    r = rows(frame=list(range(n)), gt_track=[7.0] * n, ttc_near=[3.0] * 10 + [2.0] * 10, level=[0] * 14 + [1] * 6)
    r2 = rows(frame=[10, 11], gt_track=[8.0, 8.0], track_id=["2", "2"], ttc_near=[2.0, 2.0], level=[0, 0])
    d = krs.warning_delays(pd.concat([r, r2], ignore_index=True), warn=2.7, fps=10.0)
    assert d["n_events"] == 2 and d["missed"] == 1
    assert d["median_s"] == pytest.approx(0.4)


def test_lane_g1_tolerant_by_hand():
    import lane_g1_tolerant as lgt
    lane = [[float(800 + 0.1 * y), float(y)] for y in range(300, 590, 10)]           # 29 points
    shifted4 = [[x + 4.0, y] for x, y in lane]
    shifted6 = [[x + 6.0, y] for x, y in lane]
    shorter = lane[2:]                                                                 # 2 rows fewer
    assert lgt.image_match([lane], [lane]) == {"strict": True, "tolerant": True, "why": ""}
    assert lgt.image_match([shifted4], [lane]) == {"strict": False, "tolerant": True, "why": ""}   # 4 px: strict 2 px fails
    assert lgt.image_match([shifted6], [lane])["why"] == "dx"
    assert lgt.image_match([shorter], [lane])["tolerant"] is True
    assert lgt.image_match([lane[3:]], [lane])["why"] == "rows"
    assert lgt.image_match([lane, shifted6], [lane])["why"] == "count"


def test_parity_same():
    assert dtp.same(None, float("nan"), 1e-3, rel=True)
    assert not dtp.same(1.0, None, 1e-3, rel=True)
    assert dtp.same(100.0, 100.05, 1e-3, rel=True)
    assert not dtp.same(1.0, 1.002, 1e-3, rel=False)


REPO = os.environ.get("FA26_REPO")
DTT = os.environ.get("DTT_SRC_ROOT")


@pytest.mark.skipif(not (REPO and DTT), reason="needs FA26_REPO (team repo) and DTT_SRC_ROOT (Distance_TTC_v2)")
def test_parity_passes_on_reference_outputs():
    """A fake phone run whose tracks.csv = the golden (reference) outputs must pass parity."""
    g = json.loads(GOLDEN.read_text(encoding="utf-8"))
    seq = g["sequences"][0]
    recs = []
    for fid, fr in enumerate(seq["frames"]):
        for o in fr["objects"]:
            x1, y1, x2, y2 = o["box"]
            recs.append({"frame_id": fid, "video_ms": fr["frame"] * 100, "track_id": o["track_id"], "cls": o["cls"],
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "range_m": o["fuc_z"], "ttc_s": o["ekf_h_ttc"]})
    tr = pd.DataFrame(recs)
    RangeTTC = dtp.load_reference(REPO, Path(DTT))
    rc = {"range": "fuc", "ttc": "ekf_h", "fy": seq["calib"]["fy"], "cy": seq["calib"]["cy"], "cam_h": seq["cam_h"], "bumper_m": 0}
    r = dtp.run_parity(RangeTTC, Path(DTT), tr, rc, {"cam_h": seq["cam_h"], "pad_h": seq["img_h"]})
    assert r["pass"] and r["range_frac"] == 1.0 and r["ttc_frac"] == 1.0


# --- lane_clean.py: Python mirror of LaneCleaner.kt (amendment 1d v3); same scenarios as LaneCleanerTest.kt ---
import lane_clean as lc  # noqa: E402


def _lane(f, n, jag=0.0):
    return [(f(590.0 - 4.5 * i) + (jag if i % 2 == 0 else -jag), 590.0 - 4.5 * i) for i in range(n)]


def test_lane_clean_tolerance_and_jag():
    assert lc.tol(590.0, 12.0) == 12.0 and lc.tol(270.0, 12.0) == 18.0 and lc.tol(100.0, 12.0) == 18.0
    line = lambda y: 800.0 + 1.5 * (590.0 - y)
    out = lc.clean([_lane(line, 40, jag=6.0)])
    assert len(out) == 1 and len(out[0]) == 40 and all(abs(x - line(y)) < 1.5 for x, y in out[0])


def test_lane_clean_bar_dropped_far_points_kept():
    base = _lane(lambda y: 900.0 + 1.7 * (590.0 - y), 30)
    top_x, top_y = base[-1]
    bar = [(top_x + 5.0 * 4.5 * k, top_y - 4.5 * k) for k in range(1, 9)]
    out = lc.clean([base + bar])
    assert 30 <= len(out[0]) <= 31 and all(abs(x - (900.0 + 1.7 * (590.0 - y))) < 16.0 for x, y in out[0])
    line = lambda y: 800.0 + 1.5 * (590.0 - y)
    noisy = [(line(590.0 - 4.5 * i) + ((10.0 if i % 2 == 0 else -10.0) if i >= 40 else 0.0), 590.0 - 4.5 * i) for i in range(60)]
    assert len(lc.clean([noisy])[0]) == 60
    assert len(lc.clean([_lane(lambda y: 300.0 - 5.1 * (590.0 - y), 30)])[0]) == 30
    assert lc.clean([[(100.0, 590.0), (120.0, 585.5)]]) == [[(100.0, 590.0), (120.0, 585.5)]]
