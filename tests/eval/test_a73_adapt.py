"""Tests of object_rv2/a73_adapt (run table, pseudo-label filter, 1 Hz sampling with cap, bootstrap determinism, gates).
Synthetic data worked out by hand; no GPU, no images, no network, no files outside tmp_path (numpy + pytest only)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "object_rv2" / "a73_adapt"))
import a73_adapt as AA  # noqa: E402
import foldb_eval as FB  # noqa: E402
import pseudo_labels as PL  # noqa: E402


# ---------------------------------------------------------------- run table
def test_run_table_seeds_families_and_data():
    t = AA.run_table()
    assert {r: v["seed"] for r, v in t.items()} == {"X1_s29": 29, "X1_s43": 43, "X2_s17": 17, "X2_s29": 29, "X2_s43": 43}
    assert {r for r, v in t.items() if v["family"] == "X1"} == {"X1_s29", "X1_s43"}
    assert all(v["data"] == "dd" for r, v in t.items() if r.startswith("X1"))
    assert all(v["data"] == "dd+pseudo" for r, v in t.items() if r.startswith("X2"))
    assert all(v["model"] == "yolo11n.pt" for v in t.values())          # COCO init, recipe unchanged
    assert AA.FAMILIES == {"X1": ["D-d", "X1_s29", "X1_s43"], "X2": ["X2_s17", "X2_s29", "X2_s43"]}
    assert all(r in t for r in AA.FAMILIES["X2"]) and all(r in t for r in AA.FAMILIES["X1"][1:])


def test_run_dir_rejects_unknown_run():
    assert AA.run_dir("X1_s29") == AA.OUT / "X1_s29"
    with pytest.raises(SystemExit):
        AA.run_dir("X1_s17")            # seed 17 of X1 is the existing D-d


def test_thresholds_are_the_registered_ones():
    assert AA.G1 == 0.5673 and AA.GAIN_VS_DB == 0.03 and AA.X2_GAIN_VS_X1 == 0.02
    assert (AA.DRAWS, AA.SEED) == (2000, 17)
    assert (PL.MAX_FRAMES, PL.MIN_CONF, PL.MIN_HEIGHT_PX, PL.JPEG_QUALITY) == (3000, 0.5, 8.0, 90)


def test_compose_x2_lines_appends_pseudo_and_refuses_duplicates():
    dd, ps = ["/d/a.jpg", "/d/b.jpg"], ["/p/1.jpg", "/p/2.jpg", "/p/3.jpg"]
    assert AA.compose_x2_lines(dd, ps) == dd + ps
    with pytest.raises(SystemExit):
        AA.compose_x2_lines(dd, ["/d/b.jpg"])
    with pytest.raises(SystemExit):
        AA.compose_x2_lines(dd, ["/p/1.jpg", "/p/1.jpg"])
    with pytest.raises(SystemExit):
        AA.compose_x2_lines(dd, [])


def test_data_yaml_text_has_ten_bdd_classes():
    txt = AA.data_yaml_text(Path("/mnt/d/x/list.txt"), "/val/dir")
    assert txt.startswith("train: /mnt/d/x/list.txt\nval: /val/dir\nnc: 10\nnames:\n  0: pedestrian\n")
    assert "  6: motorcycle\n  7: bicycle\n" in txt and txt.rstrip().endswith("9: traffic sign")


# ---------------------------------------------------------------- pseudo-label filter
def test_filter_dets_conf_and_height_boundaries():
    dets = [("car", 0.50, 0, 0, 40, 8),          # conf == 0.5 and height == 8: kept
            ("car", 0.49, 0, 0, 40, 40),         # conf below 0.5: dropped
            ("car", 0.90, 0, 0, 40, 7.9),        # 7.9 px high: dropped
            ("traffic light", 0.99, 0, 0, 40, 40),   # not one of the 7 classes
            ("motorcycle", 0.8, 10, 20, 50, 80),
            ("bicycle", 0.7, 1, 2, 3, 12)]
    kept, drop = PL.filter_dets(dets)
    assert kept == [(2, 0.0, 0.0, 40.0, 8.0), (6, 10.0, 20.0, 50.0, 80.0), (7, 1.0, 2.0, 3.0, 12.0)]   # BDD_10 ids 2, 6, 7
    assert drop == {"other_class": 1, "low_conf": 1, "too_small": 1}


def test_yolo_line_normalised_and_clipped():
    # box x 100..300, y 200..400 in 1000 x 500: cx 0.2, cy 0.6, w 0.2, h 0.4
    assert PL.yolo_line(2, 100, 200, 300, 400, 1000, 500) == "2 0.200000 0.600000 0.200000 0.400000"
    # box sticking out of the frame is clipped to it: x -50..50 -> 0..50, y 450..600 -> 450..500
    assert PL.yolo_line(0, -50, 450, 50, 600, 1000, 500) == "0 0.025000 0.950000 0.050000 0.100000"


# ---------------------------------------------------------------- 1 Hz sampling with cap
def test_sample_times_are_one_per_second_inside_the_video():
    assert PL.sample_times_ms(5.0) == [1000, 2000, 3000, 4000]
    assert PL.sample_times_ms(3.5) == [1000, 2000]
    assert PL.sample_times_ms(1.5) == []
    assert PL.sample_times_ms(5.0, hz=2.0) == [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]


def test_candidates_drop_pack_frame_times_only():
    dur = {"s1": 5.0, "s2": 4.0}
    # the pack frame of s1 at 2000 ms removes that sample; 1000 and 3000 are exactly 1000 ms away and stay
    cands = PL.candidate_frames(dur, ["s1", "s2"], {"s1": {2000}})
    assert cands == [("s1", 1000), ("s1", 3000), ("s1", 4000), ("s2", 1000), ("s2", 2000), ("s2", 3000)]
    assert PL.candidate_frames(dur, ["s2"], {}) == [("s2", 1000), ("s2", 2000), ("s2", 3000)]


def test_spread_evenly_cap_and_order():
    items = list(range(10000))
    pick = PL.spread_evenly(items, 3000)
    assert len(pick) == 3000 and len(set(pick)) == 3000 and pick == sorted(pick)
    assert pick[0] == 0 and pick[-1] == 9999
    gaps = [b - a for a, b in zip(pick, pick[1:])]
    assert min(gaps) >= 3 and max(gaps) <= 4                   # 9999 / 2999 = 3.33 -> gaps of 3 or 4
    assert PL.spread_evenly(items[:2500], 3000) == items[:2500]   # below the cap: everything
    assert PL.spread_evenly(items, 0) == []
    assert PL.spread_evenly(items, 3000) == pick                # deterministic


def test_sampling_one_hz_capped_over_sessions():
    dur = {"a": 2000.0, "b": 2000.0}                            # 1999 samples each at 1 Hz
    cands = PL.candidate_frames(dur, ["a", "b"], {})
    assert len(cands) == 2 * 1999
    pick = PL.spread_evenly(cands, 3000)
    assert len(pick) == 3000
    assert {s for s, _ in pick} == {"a", "b"}                    # both sessions contribute
    assert abs(sum(s == "a" for s, _ in pick) - 1500) <= 2       # in proportion to their length


def test_frame_names_and_stem_parsing_round_trip():
    assert PL.frame_name("20261004_082052", 12000) == "20261004_082052__frames__00012000_ps"
    assert PL.parse_stem("20261004_082052__frames__00012000_grid") == ("20261004_082052", 12000)
    assert PL.parse_stem("20261004_082052/frames/00012000_grid.jpg") == ("20261004_082052", 12000)
    assert PL.parse_stem(PL.frame_name("20261004_130656", 7000)) == ("20261004_130656", 7000)
    assert PL.parse_stem("dashcam_frames/VID_20261004_101010_0001.jpg") is None
    pairs = PL.collect_stem_pairs({"human": [{"stem": "20261004_092055__frames__00002000_grid", "fold": "A"}],
                                   "x": ["20261004_092055__frames__00004000_grid", "dash:1-2"]})
    assert pairs == {"20261004_092055": {2000, 4000}}


def test_overlap_check_is_empty_or_refuses():
    ours = [("20261004_092055", 1000), ("20261004_094055", 2000)]
    sha = {"aa": "x", "bb": "y"}
    clean = PL.compute_overlap(ours, sha, {("20261004_082052", 12000)}, {"cc"}, {"20261004_082052"})
    assert clean == {"filename_overlap": [], "sha256_overlap": [], "session_overlap": [], "verdict": "no_overlap"}
    assert PL.compute_overlap(ours, sha, {("20261004_092055", 1000)}, set(), set())["filename_overlap"] == ["20261004_092055/1000"]
    assert PL.compute_overlap(ours, sha, set(), {"bb"}, set())["sha256_overlap"] == ["bb"]
    bad = PL.compute_overlap(ours, sha, set(), set(), {"20261004_094055"})
    assert bad["session_overlap"] == ["20261004_094055"] and bad["verdict"] == "overlap"


def test_disk_rule_needs_2gb_after_writing():
    assert PL.disk_ok(10 * 10 ** 9, 3000 * PL.EST_JPEG_BYTES)            # 10 - 2.1 = 7.9 GB left
    assert not PL.disk_ok(4 * 10 ** 9, 3000 * PL.EST_JPEG_BYTES)         # 4 - 2.1 = 1.9 GB left
    assert PL.disk_ok(2 * 10 ** 9, 0) and not PL.disk_ok(2 * 10 ** 9 - 1, 0)


# ---------------------------------------------------------------- bootstrap
def frames_of(values_by_group, per_group=2):
    """Frames with a stub score "v"; AP stub = mean of v, so a series AP is easy to compute by hand."""
    return [{"frame_file": "s%d/%d" % (g, i), "group": "s%d" % g, "v": v} for g, v in enumerate(values_by_group) for i in range(per_group)]


def stub_ap(frames):
    return sum(f["v"] for f in frames) / len(frames)


def test_bootstrap_constant_difference_and_determinism():
    left = [frames_of([0.5] * 4), frames_of([0.7] * 4)]       # mean of seeds 0.6
    right = [frames_of([0.2] * 4)]
    a = FB.paired_session_bootstrap(left, right, stub_ap, draws=200, seed=17)
    b = FB.paired_session_bootstrap(left, right, stub_ap, draws=200, seed=17)
    assert a == b                                             # same seed, same result
    assert a["mean"] == pytest.approx(0.4)
    assert a["ci95"] == pytest.approx([0.4, 0.4]) and a["ci_above_zero"] is True
    assert (a["n_frames"], a["n_groups"], a["draws"], a["seed"]) == (8, 4, 200, 17)


def test_bootstrap_ci_crosses_zero_when_sessions_disagree():
    # per-session differences +0.5, -0.4, +0.5, -0.4: mean +0.05, but 5 of 16 resamples of 4 sessions have a negative mean
    left, right = [frames_of([0.9, 0.1, 0.9, 0.1])], [frames_of([0.4, 0.5, 0.4, 0.5])]
    r = FB.paired_session_bootstrap(left, right, stub_ap, draws=2000, seed=17)
    assert r["mean"] == pytest.approx(0.05)
    assert r["ci95"][0] < 0 < r["ci95"][1] and r["ci_above_zero"] is False
    assert r == FB.paired_session_bootstrap(left, right, stub_ap, draws=2000, seed=17)


def test_bootstrap_resamples_sessions_not_frames():
    # one session of 2 frames holds the whole effect: every draw that misses it has difference 0
    left, right = [frames_of([1.0, 0.0, 0.0])], [frames_of([0.0, 0.0, 0.0])]
    r = FB.paired_session_bootstrap(left, right, stub_ap, draws=500, seed=17)
    assert r["mean"] == pytest.approx(1 / 3) and r["ci95"][0] == 0.0 and r["n_groups"] == 3


def test_align_frames_keeps_common_sorted():
    a = [{"frame_file": "b"}, {"frame_file": "a"}, {"frame_file": "c"}]
    b = [{"frame_file": "c"}, {"frame_file": "a"}]
    al = FB.align_frames([a, b])
    assert [f["frame_file"] for f in al[0]] == ["a", "c"] and [f["frame_file"] for f in al[1]] == ["a", "c"]


def test_slim_frames_needs_truth_counts_and_adds_group():
    fr = {"frame_file": "20261004_082052/frames/1_grid.jpg", "conf": [0.9], "tp": [1], "label": ["car"], "n_obj_by_class": {"car": 1},
          "other": 5}
    out = FB.slim_frames([fr], lambda f: f.split("/")[0])
    assert out == [{"frame_file": fr["frame_file"], "conf": [0.9], "tp": [1], "label": ["car"], "n_obj_by_class": {"car": 1},
                    "group": "20261004_082052"}]
    with pytest.raises(SystemExit):
        FB.slim_frames([{"frame_file": "x", "conf": []}], lambda f: f)


def test_tag_of_has_no_separators():
    assert FB.tag_of("X1_s29") == "x1s29" and FB.tag_of("D-d") == "dd"


# ---------------------------------------------------------------- gates
def fam_inputs(x1=0.40, x2=None, bdd_x1=0.58, bdd_x2=0.58, d_b=0.30, drop=()):
    frames = {"D-b": frames_of([d_b] * 4)}
    bdd = {"D-b": 0.5, "D-d": bdd_x1, "X1_s29": bdd_x1, "X1_s43": bdd_x1}
    for r in AA.FAMILIES["X1"]:
        frames[r] = frames_of([x1] * 4)
    if x2 is not None:
        for r in AA.FAMILIES["X2"]:
            frames[r], bdd[r] = frames_of([x2] * 4), bdd_x2
    for r in drop:
        frames.pop(r), bdd.pop(r)
    return bdd, frames


def test_gate_passes_when_bdd_kept_and_a73_gain_has_ci_above_zero():
    bdd, frames = fam_inputs()
    res = AA.evaluate(bdd, frames, stub_ap, draws=100)
    x1 = res["families"]["X1"]
    assert x1["keep_bdd"]["pass"] and x1["a73_gain"]["pass"]
    assert x1["a73_gain"]["diff"] == pytest.approx(0.10)
    assert res["winner"] == "X1" and res["pass"] is True and res["X2_vs_X1"] is None


def test_gate_fails_on_forgetting_bdd_small_gain_or_missing_seed():
    bdd, frames = fam_inputs(bdd_x1=0.55)                        # mean 0.55 < 0.5673
    r = AA.evaluate(bdd, frames, stub_ap, draws=100)
    assert not r["families"]["X1"]["keep_bdd"]["pass"] and r["pass"] is False
    bdd, frames = fam_inputs(x1=0.329)                           # +0.029 < +0.03
    assert not AA.evaluate(bdd, frames, stub_ap, draws=100)["families"]["X1"]["a73_gain"]["pass"]
    bdd, frames = fam_inputs(drop=("X1_s43",))                   # 2 of 3 seeds: the mean over seeds is not available
    r = AA.evaluate(bdd, frames, stub_ap, draws=100)
    assert r["families"]["X1"]["complete"] is False and r["pass"] is False


def test_gate_needs_ci_above_zero_not_only_the_mean():
    bdd, frames = fam_inputs()
    for r in AA.FAMILIES["X1"]:
        frames[r] = frames_of([0.9, 0.1, 0.9, 0.1])             # mean 0.5 over sessions
    frames["D-b"] = frames_of([0.4, 0.5, 0.4, 0.5])              # +0.5, -0.4, +0.5, -0.4 per session: mean gain 0.05 >= 0.03
    g = AA.evaluate(bdd, frames, stub_ap, draws=2000)["families"]["X1"]["a73_gain"]
    assert g["diff"] == pytest.approx(0.05) and g["ci95"][0] < 0 and g["pass"] is False


def test_x2_preferred_only_with_plus_002_and_ci_above_zero():
    bdd, frames = fam_inputs(x1=0.40, x2=0.43)
    r = AA.evaluate(bdd, frames, stub_ap, draws=100)
    assert r["X2_vs_X1"]["diff"] == pytest.approx(0.03) and r["X2_vs_X1"]["pass"] and r["winner"] == "X2"
    bdd, frames = fam_inputs(x1=0.40, x2=0.41)                   # +0.01 < +0.02: keep the simpler X1
    r = AA.evaluate(bdd, frames, stub_ap, draws=100)
    assert r["X2_pass"] is False and r["X1_pass"] is True and r["winner"] == "X1"
    bdd, frames = fam_inputs(x1=0.40, x2=0.45, bdd_x2=0.50)       # X2 forgets BDD
    assert AA.evaluate(bdd, frames, stub_ap, draws=100)["winner"] == "X1"


def test_x2_s17_stop_rule():
    ok, why = AA.x2_s17_rule(0.58, 0.40, 0.3479)
    assert ok is True and "passes" in why
    ok, why = AA.x2_s17_rule(0.56, 0.45, 0.3479)
    assert ok is False and "keep_bdd" in why
    ok, why = AA.x2_s17_rule(0.58, 0.3779 - 0.001, 0.3479)       # needs >= 0.3779
    assert ok is False and "AP7" in why
    assert AA.x2_s17_rule(0.5673, 0.40, 0.3479)[0] is True        # threshold itself passes (>=)


def test_autopilot_line_contract_keys_and_json():
    bdd, frames = fam_inputs()
    line = AA.autopilot_line(AA.evaluate(bdd, frames, stub_ap, draws=100))
    assert set(line) == {"pass", "metric", "value", "threshold", "note"}
    assert line["pass"] is True and line["threshold"] == 0.03 and line["value"] == pytest.approx(0.10)
    assert json.loads(json.dumps(line)) == line
    bdd, frames = fam_inputs(bdd_x1=0.50)
    failed = AA.autopilot_line(AA.evaluate(bdd, frames, stub_ap, draws=100))
    assert failed["pass"] is False and isinstance(failed["note"], str) and "X1" in failed["note"]
