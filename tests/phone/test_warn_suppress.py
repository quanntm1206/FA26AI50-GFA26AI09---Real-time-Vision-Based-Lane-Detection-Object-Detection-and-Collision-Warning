"""amendment 40: optional FCW onset suppressors S2-S5 of scripts/phone/warn_rules_replay.py. Synthetic data only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()


def track(n=30, z0=40.0, closing=10.0, *, tid=1, lead=1, rng=40.0) -> pd.DataFrame:
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    return pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": "car", "y1": 0.0, "y2": 100.0 * z0 / z, "v2m_m": z,
                         "range_m": rng, "is_lead": lead, "predicted": 0, "level": 0, "ttc_s": np.nan})


def three_tracks() -> pd.DataFrame:
    return pd.concat([track(tid=1, lead=1), track(tid=2, lead=0, closing=4.0, z0=30.0), track(tid=3, lead=1, closing=6.0, z0=25.0)],
                     ignore_index=True)


def test_no_suppress_identical_and_baseline_warns():
    tr = three_tracks()
    lv0, ttc0 = wr.mirror(tr, P)
    assert lv0.max() >= 1
    for sup in (None, {}):
        lv, ttc = wr.mirror(tr, P, suppress=sup)
        np.testing.assert_array_equal(lv, lv0)
        np.testing.assert_array_equal(ttc, ttc0)


def test_s2_speed():
    tr = track()
    lv0, ttc0 = wr.mirror(tr, P)
    assert lv0.max() >= 1
    slow = wr.mirror(tr.assign(ego_speed_mps=10 / 3.6), P, suppress={"S2": {"v_min_kmh": 20.0}})[0]
    assert slow.max() == 0
    fast = wr.mirror(tr.assign(ego_speed_mps=40 / 3.6), P, suppress={"S2": {"v_min_kmh": 20.0}})[0]
    np.testing.assert_array_equal(fast, lv0)
    nan = wr.mirror(tr.assign(ego_speed_mps=np.nan), P, suppress={"S2": {"v_min_kmh": 20.0}})[0]
    np.testing.assert_array_equal(nan, lv0)


def test_s2_missing_ego_column_raises():
    with pytest.raises(ValueError):
        wr.mirror(track(), P, suppress={"S2": {"v_min_kmh": 20.0}})


def test_s2_only_lead_rows():
    tr = track(lead=0)
    lv0, _ = wr.mirror(tr, P)
    lv = wr.mirror(tr.assign(ego_speed_mps=1.0), P, suppress={"S2": {"v_min_kmh": 20.0}})[0]
    np.testing.assert_array_equal(lv, lv0)


def test_s3_required_deceleration():
    tr = track(closing=10.0, z0=30.0, rng=40.0)     # v = 10 m/s, a_req = 100 / (2 * 38) = 1.32
    lv0, _ = wr.mirror(tr, P)
    assert lv0.max() >= 1
    assert wr.mirror(tr, P, suppress={"S3": {"a_thr": 2.0, "d0": 2.0}})[0].max() == 0
    np.testing.assert_array_equal(wr.mirror(tr, P, suppress={"S3": {"a_thr": 1.0, "d0": 2.0}})[0], lv0)
    assert 100 / (2 * max(50 - 2, 0.5)) == pytest.approx(1.0417, abs=1e-3)


def test_s3_missing_range_is_level_zero():
    tr = track(rng=np.nan)
    assert wr.mirror(tr, P, suppress={"S3": {"a_thr": 0.0, "d0": 2.0}})[0].max() == 0


def test_s4_blocks_new_onset_only():
    tr = track()
    lv0, _ = wr.mirror(tr, P)
    first = int(np.argmax(lv0 >= 1))
    assert first > 0
    sup = {"S4": {"a_brake": 2.0}}
    before = wr.mirror(tr.assign(ego_along_mps2=-3.0), P, suppress=sup)[0]
    assert before.max() == 0                                     # braking all along: every row is a blocked onset
    along = np.where(np.arange(len(tr)) <= first, 0.0, -3.0)     # braking starts after the onset row
    after = wr.mirror(tr.assign(ego_along_mps2=along), P, suppress=sup)[0]
    np.testing.assert_array_equal(after, lv0)
    nan = wr.mirror(tr.assign(ego_along_mps2=np.nan), P, suppress=sup)[0]
    np.testing.assert_array_equal(nan, lv0)


def test_s4_onset_blocked_before_onset_brake():
    tr = track()
    lv0, _ = wr.mirror(tr, P)
    first = int(np.argmax(lv0 >= 1))
    along = np.where(np.arange(len(tr)) <= first, -3.0, 0.0)     # brake up to and including the onset row, then released
    lv = wr.mirror(tr.assign(ego_along_mps2=along), P, suppress={"S4": {"a_brake": 2.0}})[0]
    assert lv[first] == 0
    assert lv[first + 1] == lv0[first + 1] or lv[first + 1] == 0   # released: a later onset is allowed
    assert lv.max() >= 1


def _hist(r, z, dt=0.1):
    return [(k * dt, rk, zk) for k, (rk, zk) in enumerate(zip(r, z))]


def test_s5_loom():
    n = 11
    t_now = 1.0
    closing = _hist([0.5] * n, np.linspace(20, 10, n))
    assert wr._loom_ok(closing, t_now, 0.4, 0.5)
    receding = _hist([0.5] * n, np.linspace(10, 20, n))
    assert not wr._loom_ok(receding, t_now, 0.4, 0.5)
    dip = _hist([0.5] * 8 + [0.2] + [0.5] * 2, np.linspace(20, 10, n))
    assert not wr._loom_ok(dip, t_now, 0.4, 0.5)
    assert wr._loom_ok(dip, t_now, 0.4, 0.15)                   # the dip (t = 0.8 s) is older than a 0.15 s window


def test_s5_window_needs_two_samples():
    assert not wr._loom_ok([(1.0, 0.5, 10.0)], 1.0, 0.4, 0.5)
    assert not wr._loom_ok(_hist([0.5, 0.5], [20, 19]), 1.0, 0.4, 0.5)   # samples older than the window


def test_s5_in_mirror():
    tr = track()
    lv0, _ = wr.mirror(tr, P)
    kept = wr.mirror(tr, P, suppress={"S5": {"tau": 0.0, "t_loom": 0.5}})[0]   # first rows lack 2 samples, so only <=
    assert (kept <= lv0).all() and kept[18] == lv0[18] == 1
    assert wr.mirror(tr, P, suppress={"S5": {"tau": 1e6, "t_loom": 0.5}})[0].max() == 0


def test_parse_and_suffix():
    sup = wr.parse_suppress("S2:v_min_kmh=20;S3:a_thr=3,d0=2")
    assert sup == {"S2": {"v_min_kmh": 20.0}, "S3": {"a_thr": 3.0, "d0": 2.0}}
    assert wr.suppress_suffix(sup) == "_S2v20_S3a3d2"
    assert wr.suppress_suffix(None) == ""
    assert wr.suppress_suffix(wr.parse_suppress("S5:tau=0.5,t_loom=1;S4:a_brake=2.5")) == "_S4a2.5_S5t0.5t1"
    for bad in ("S9:x=1", "S2:foo=1", "S3:a_thr=3", "S2", "", "S2:v_min_kmh=1;S2:v_min_kmh=2"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


def _make_run(root: Path, name: str, video: str, tr: pd.DataFrame) -> Path:
    run = root / name
    run.mkdir(parents=True)
    tr.to_csv(run / "tracks.csv", index=False)
    (run / "headless.json").write_text(json.dumps({"video": video}), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({"settings": {"run_config": {}}}), encoding="utf-8")
    return run


def test_ego_mapping_and_attach(tmp_path):
    k = _make_run(tmp_path / "runs", "r0", "kitti_0005.mp4", track())
    assert wr.ego_csv_path(tmp_path / "e", k) == tmp_path / "e" / "kitti_0005.csv"
    a = _make_run(tmp_path / "runs", "LaneTeach_123_x", "other.mp4", track())
    assert wr.ego_csv_path(tmp_path / "e", a) == tmp_path / "e" / "a73_123.csv"
    t = _make_run(tmp_path / "runs", "q", "T_77.mp4", track())
    assert wr.ego_csv_path(tmp_path / "e", t) == tmp_path / "e" / "a73_77.csv"
    ego = pd.DataFrame({"video_ms": [0, 100, 1000], "speed_mps": [1.0, 2.0, 9.0], "along_mps2": [0.1, 0.2, 0.9]})
    out = wr.attach_ego(pd.DataFrame({"video_ms": [0, 40, 60, 260, 1100, 2000]}), ego)
    assert out.ego_speed_mps.iloc[:3].tolist() == [1.0, 1.0, 2.0]
    assert np.isnan(out.ego_speed_mps.iloc[3])            # 160 ms from the nearest sample
    assert out.ego_speed_mps.iloc[4] == 9.0 and np.isnan(out.ego_speed_mps.iloc[5])


def test_cli_suffix_default_identical_and_missing_ego(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "r0", "kitti_0005.mp4", three_tracks())
    o1, o2, o3 = tmp_path / "o1", tmp_path / "o2", tmp_path / "o3"
    assert wr.main(["--runs", str(runs), "--out", str(o1)]) == 0
    assert wr.main(["--runs", str(runs), "--out", str(o2), "--suppress", "S3:a_thr=0,d0=2"]) == 0
    assert (o2 / "base_r0_S3a0d2" / "tracks.csv").is_file() and not (o2 / "base_r0").exists()
    pd.testing.assert_frame_equal(pd.read_csv(o1 / "base_r0" / "tracks.csv"), pd.read_csv(o2 / "base_r0_S3a0d2" / "tracks.csv"))
    ego = tmp_path / "ego"
    with pytest.raises(FileNotFoundError):
        wr.main(["--runs", str(runs), "--out", str(o3), "--ego-dir", str(ego), "--suppress", "S2:v_min_kmh=20"])
    ego.mkdir()
    pd.DataFrame({"video_ms": range(0, 3000, 100), "speed_mps": 1.0, "along_mps2": 0.0}).to_csv(ego / "kitti_0005.csv", index=False)
    assert wr.main(["--runs", str(runs), "--out", str(o3), "--ego-dir", str(ego), "--suppress", "S2:v_min_kmh=20"]) == 0
    assert pd.read_csv(o3 / "base_r0_S2v20" / "tracks.csv").query("is_lead == 1").level.max() == 0

def _two_onsets(gap_ms):
    return pd.concat([track(tid=1), track(tid=2).assign(video_ms=lambda d: d.video_ms + gap_ms)], ignore_index=True)


def _onset_ms(tr, lv, tid):
    m = (tr.track_id.to_numpy() == tid) & (lv >= 1)
    return float(tr.video_ms.to_numpy()[m].min()) if m.any() else None


def test_s6_r0_blocks_new_onset_at_standstill():
    tr = track()
    lv0, _ = wr.mirror(tr, P)
    sup = {"S6": {"v_stop_kmh": 5.0, "rep_s": 0.0}}
    assert wr.mirror(tr.assign(ego_speed_mps=2 / 3.6), P, suppress=sup)[0].max() == 0
    np.testing.assert_array_equal(wr.mirror(tr.assign(ego_speed_mps=30 / 3.6), P, suppress=sup)[0], lv0)
    np.testing.assert_array_equal(wr.mirror(tr.assign(ego_speed_mps=np.nan), P, suppress=sup)[0], lv0)


def test_s6_r0_ongoing_warning_kept():
    tr = track()
    lv0, _ = wr.mirror(tr, P)
    first = int(np.argmax(lv0 >= 1))
    speed = np.where(np.arange(len(tr)) <= first, 30 / 3.6, 2 / 3.6)     # fast at the onset, standstill afterwards
    lv = wr.mirror(tr.assign(ego_speed_mps=speed), P, suppress={"S6": {"v_stop_kmh": 5.0, "rep_s": 0.0}})[0]
    np.testing.assert_array_equal(lv, lv0)


def test_s6_rep_scene_memory():
    sup = {"S6": {"v_stop_kmh": 5.0, "rep_s": 10.0}}
    for gap, second in ((3000, False), (12000, True)):
        tr = _two_onsets(gap).assign(ego_speed_mps=0.0)
        lv0, _ = wr.mirror(tr, P)
        assert _onset_ms(tr, lv0, 1) is not None and _onset_ms(tr, lv0, 2) is not None
        lv = wr.mirror(tr, P, suppress=sup)[0]
        assert _onset_ms(tr, lv, 1) == _onset_ms(tr, lv0, 1)            # the first onset is allowed
        assert (_onset_ms(tr, lv, 2) is not None) == second


def test_s6_parse_suffix():
    sup = wr.parse_suppress("S6:v_stop_kmh=5,rep_s=10")
    assert sup == {"S6": {"v_stop_kmh": 5.0, "rep_s": 10.0}} and wr.suppress_suffix(sup) == "_S6v5r10"


def test_ego_mapping_comma(tmp_path):
    e = tmp_path / "e"
    r = _make_run(tmp_path / "runs", "pcD1ekfh_c051", "other.mp4", track())
    assert wr.ego_csv_path(e, r) == e / "comma_c051.csv"
    r2 = _make_run(tmp_path / "runs", "zzz", "c007.mp4", track())
    assert wr.ego_csv_path(e, r2) == e / "comma_c007.csv"



# ---- amendment 49: S9 oncoming-left onset gate -------------------------------------------------------------------------------------
CAL = {"cx": 0.0, "v0": 0.0, "H": 1.5}
S9 = {"S9": {"m": 9.0, "hw": 1.0, "win": 1.0, "min_rows": 3.0}}


def s9_track(x_m, *, closing=20.0, z0=40.0, n=20, ego=8.0) -> pd.DataFrame:
    """Lead track at lateral position x_m (m, calib CAL) with range = z; box centre u such that X = x_m."""
    tr = track(n=n, z0=z0, closing=closing)
    tr["range_m"] = tr["v2m_m"]
    u = x_m * tr["y2"] / CAL["H"]
    return tr.assign(x1=u, x2=u, ego_speed_mps=ego)


def test_s9_parse_suffix():
    sup = wr.parse_suppress("S9:m=9,hw=1.0")
    assert sup == S9
    assert wr.suppress_suffix(sup) == "_S9m9hw1.0"
    assert wr.suppress_suffix(wr.parse_suppress("S9:m=9,hw=1.5,win=2,min_rows=4")) == "_S9m9hw1.5w2n4"
    for bad in ("S9:m=9", "S9:hw=1", "S9:m=9,hw=1,foo=2"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


def test_s9_oncoming_left_onset_blocked():
    tr = s9_track(-3.0)
    lv0, _ = wr.mirror(tr, P)
    assert lv0.max() >= 1
    lv = wr.mirror(tr, P, suppress=S9, calib=CAL)[0]
    assert lv.max() == 0                                    # closing 20 > 8 + 9 and X = -3 < -1 at every onset


def test_s9_right_side_kept():
    tr = s9_track(3.0)
    lv0, _ = wr.mirror(tr, P)
    assert lv0.max() >= 1
    np.testing.assert_array_equal(wr.mirror(tr, P, suppress=S9, calib=CAL)[0], lv0)


def test_s9_same_direction_lead_kept():
    tr = s9_track(-3.0, closing=5.0, z0=14.0, n=25)
    lv0, _ = wr.mirror(tr, P)
    assert lv0.max() >= 1
    np.testing.assert_array_equal(wr.mirror(tr, P, suppress=S9, calib=CAL)[0], lv0)   # 5 < 8 + 9


def test_s9_too_few_rows_kept():
    tr = s9_track(-3.0)
    lv0, _ = wr.mirror(tr, P)
    first = int(np.argmax(lv0 >= 1))
    assert first >= 2
    sup = {"S9": {**S9["S9"], "min_rows": float(first + 2)}}   # the window holds first + 1 rows at the onset (< min_rows)
    np.testing.assert_array_equal(wr.mirror(tr, P, suppress=sup, calib=CAL)[0], lv0)


def test_s9_ego_nan_kept():
    tr = s9_track(-3.0)
    lv0, _ = wr.mirror(tr, P)
    nan = wr.mirror(tr.assign(ego_speed_mps=np.nan), P, suppress=S9, calib=CAL)[0]
    np.testing.assert_array_equal(nan, lv0)


def test_s9_missing_calib_raises():
    with pytest.raises(ValueError):
        wr.mirror(s9_track(-3.0), P, suppress=S9)
    with pytest.raises(ValueError):
        wr.mirror(s9_track(-3.0), P, suppress=S9, calib={"cx": 0.0})


def test_s9_calib_lookup(tmp_path):
    runs = tmp_path / "runs"
    a73 = _make_run(runs, "LaneTeach_20260101_120000_x", "v.mp4", track())
    kit = _make_run(runs, "r0", "kitti_0005.mp4", track())
    other = _make_run(runs, "zz", "zz.mp4", track())
    one = {"cx": 1.0, "v0": 2.0, "H": 3.0}
    assert wr.resolve_calib(one, a73) == one
    cmap = {"20260101_120000": {"cx": 1, "v0": 2, "H": 3}, "kitti_0005": {"cx": 4, "v0": 5, "H": 6}, "default": {"cx": 7, "v0": 8, "H": 9}}
    assert wr.resolve_calib(cmap, a73)["cx"] == 1
    assert wr.resolve_calib(cmap, kit)["cx"] == 4
    assert wr.resolve_calib(cmap, other)["cx"] == 7
    assert wr.resolve_calib({"r0": {"cx": 0, "v0": 0, "H": 1}, **cmap}, kit)["H"] == 1     # run folder name wins
    with pytest.raises(ValueError):
        wr.resolve_calib({"kitti_0005": cmap["kitti_0005"]}, other)
    with pytest.raises(ValueError):
        wr.resolve_calib(None, other)


def test_s9_cli(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "r0", "kitti_0005.mp4", s9_track(-3.0).drop(columns="ego_speed_mps"))
    ego = tmp_path / "ego"
    ego.mkdir()
    pd.DataFrame({"video_ms": range(0, 3000, 100), "speed_mps": 8.0, "along_mps2": 0.0}).to_csv(ego / "kitti_0005.csv", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": CAL}), encoding="utf-8")
    args = ["--runs", str(runs), "--ego-dir", str(ego), "--suppress", "S9:m=9,hw=1.0", "--variants", "base"]
    assert wr.main([*args, "--out", str(tmp_path / "o1"), "--calib", str(cal)]) == 0
    out = pd.read_csv(tmp_path / "o1" / "base_r0_S9m9hw1.0" / "tracks.csv")
    assert out.level.max() == 0
    with pytest.raises(SystemExit):
        wr.main([*args, "--out", str(tmp_path / "o2")])
    cal.write_text(json.dumps({"other": CAL}), encoding="utf-8")
    with pytest.raises(ValueError):
        wr.main([*args, "--out", str(tmp_path / "o3"), "--calib", str(cal)])
