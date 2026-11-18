"""Tests of scripts/phone/lane_replay.py (PC replay of the app lane path): metrics by hand, simulate on a 5-result synthetic run,
compare-phone, and the model-input / decode / bitmap-mapping step with a fake model. numpy (+ cv2 for the preprocess tests) only."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import lane_replay as lr  # noqa: E402
import lane_stability  # noqa: E402
import score_g3_frame as g3  # noqa: E402

W, H = 1000, 720
CTF = 0.17
TOP, CH = g3.app_crop(W, H, CTF)               # (122, 359)
Y_REF = TOP + 0.85 * CH


def _res(video_ms, lanes, w=W, h=H):
    return {"video_ms": video_ms, "img_w": w, "img_h": h, "lanes": [np.asarray(l, dtype=float) for l in lanes]}


def _line(x_bottom, slope=0.2, y0=480.0, y1=200.0, n=15):
    ys = np.linspace(y0, y1, n)
    return [(x_bottom + slope * (y0 - y), y) for y in ys]


def _lane_str(lane):
    return ";".join(f"{x:.1f}:{y:.1f}" for x, y in lane)


# ---- J1


def test_j1_straight_line_is_zero():
    assert lr.j1_jaggedness([_res(0, [_line(300.0), _line(700.0)])]) == pytest.approx(0.0, abs=1e-9)


def test_j1_zigzag_known_value_and_width_rescale():
    zz = [(100.0 + (10.0 if i % 2 else 0.0), 500.0 - 10.0 * i) for i in range(5)]    # x 0, 10, 0, 10, 0 -> |second diff| = 20
    assert lr.j1_jaggedness([_res(0, [zz], w=1640, h=590)]) == pytest.approx(20.0)
    assert lr.j1_jaggedness([_res(0, [zz], w=820, h=590)]) == pytest.approx(40.0)        # rescaled to 1640 wide
    assert lr.j1_jaggedness([_res(0, [zz[:2]])]) is None                                 # < 3 points: no second difference


def test_j1_is_the_median_over_all_second_differences():
    a = [(0.0, 500.0), (10.0, 490.0), (0.0, 480.0)]                  # one value: 20
    b = [(0.0, 500.0), (0.0, 490.0), (0.0, 480.0), (0.0, 470.0)]     # two values: 0, 0
    assert lr.j1_jaggedness([_res(0, [a, b], w=1640)]) == pytest.approx(0.0)         # values 20, 0, 0
    assert lr.j1_jaggedness([_res(0, [a, a, a, b], w=1640)]) == pytest.approx(20.0)  # values 20, 20, 20, 0, 0


# ---- J3


def test_j3_hand_made_sequence_and_window():
    frames = [0, 100, 200, 300, 400]
    series = [(100.0, None), (110.0, None), (110.0, 500.0), (130.0, 505.0), (130.0, 505.0)]
    # left |dx|: 10, 0, 20, 0 ; right: only 200 -> 300 (5) and 300 -> 400 (0)
    r = lr.j3_p90(frames, series, 0, 400)
    assert r["n_left"] == 4 and r["n_right"] == 2 and r["n"] == 6
    assert r["left_p90"] == pytest.approx(np.percentile([10, 0, 20, 0], 90))
    assert r["right_p90"] == pytest.approx(4.5)
    assert r["p90"] == pytest.approx(np.percentile([10, 0, 20, 0, 5, 0], 90))
    w = lr.j3_p90(frames, series, 100, 300)                     # pairs inside the window only: 100-200, 200-300
    assert w["n_left"] == 2 and w["left_p90"] == pytest.approx(np.percentile([0, 20], 90))
    assert lr.j3_p90([0, 100], [(None, None), (None, None)], 0, 100)["p90"] is None


def test_j3_known_p90():
    frames = list(range(0, 1100, 100))                            # 11 frames, 10 pairs
    xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    r = lr.j3_p90(frames, [(x, None) for x in xs], 0, 1000)
    assert r["p90"] == pytest.approx(1.0)
    jump = [(x, None) for x in xs[:-1]] + [(40.0, None)]
    assert lr.j3_p90(frames, jump, 0, 1000)["p90"] == pytest.approx(np.percentile([1] * 9 + [31], 90))


# ---- stability / decision metrics equal lane_stability.py


def _write_run(run: Path, lane_rows, frame_ms=None, w=W, h=H):
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "lanes.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "video_ms", "img_w", "img_h", "n_lanes", "lanes"])
        for i, (t, s) in enumerate(lane_rows):
            wr.writerow([i + 1, t, w, h, s.count("|") + 1 if s else 0, s])
    if frame_ms is not None:
        with open(run / "metrics.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_ns", "video_ms", "lane_seq"])
            for k, t in enumerate(frame_ms):
                wr.writerow([k, t, 0])
    return run


def test_stability_matches_lane_stability_run_stability(tmp_path):
    left, right = _lane_str(_line(300.0)), _lane_str(_line(700.0))
    right_short = _lane_str(_line(700.0, y1=300.0))
    rows = [(0, f"{left}|{right}"), (100, right), (200, f"{left}|{right_short}"), (300, f"{left}|{right}")]
    run = _write_run(tmp_path / "run", rows)
    ref = lane_stability.run_stability(run, CTF)
    got = lr.stability(lr.read_results(run), CTF)
    for k, v in ref.items():
        if k not in ("run",):
            assert got[k] == pytest.approx(v) if v is not None else got[k] is None, k
    assert got["J2_right"] == ref["far_jump_right_share_gt40px"] == pytest.approx(2 / 3)
    assert got["J2_left"] == ref["far_jump_left_share_gt40px"]


# ---- simulate on a 5-result synthetic run


def _synthetic(tmp_path):
    t_res = [0, 100, 200, 300, 400]
    frames = list(range(0, 501, 50))                                              # 11 frames
    raw_items, lane_rows = {}, []
    for k, t in enumerate(t_res):
        left = _line(300.0 + 10.0 * k)                                            # drifts 10 px per result
        right = _line(700.0)
        raw_items[str(t)] = {"img_w": W, "img_h": H, "lanes": lr.encode_raw([left, right])}
        lane_rows.append((t, _lane_str(left) + "|" + _lane_str(right)))
    run = _write_run(tmp_path / "run", lane_rows, frames)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    return run, raw, frames


def test_simulate_counts_files_and_hud_interpolation(tmp_path):
    run, raw, frames = _synthetic(tmp_path)
    out = tmp_path / "sim"
    s = lr.simulate(raw, run, "v2", out)
    assert s["results"] == 5 and s["frames"] == 11
    off = json.loads((out / "offline_run.json").read_text())
    assert len(off["items"]) == 5
    assert [it["video_ms"] for it in off["items"]] == [0, 100, 200, 300, 400]
    assert off["params"]["variant"] == "v2"
    assert len(g3.read_offline_items(out / "offline_run.json")) == 5                # score_g3_frame --offline-run format
    hud = [json.loads(l) for l in (out / "hud_lanes.jsonl").read_text().splitlines()]
    assert [h["video_ms"] for h in hud] == frames
    m = json.loads((out / "metrics.json").read_text())
    assert m["counts"]["lane_results"] == 5 and m["counts"]["frames"] == 11 and m["counts"]["hud_frames"] == 11
    assert m["counts"]["results_with_lanes"] == 5 and m["counts"]["results_missing_raw"] == 0
    assert m["params"]["variant"] == "v2" and m["params"]["j3_window_min"] == [5.0, 20.0]
    assert m["J1"] < 0.5                                                              # straight lines (only .1 px rounding noise)
    assert m["J2"]["left"] == 0.0 and m["J2"]["right"] == 0.0
    # frame 150: results 0 and 100 are in (r0 = result 0 at 0 ms, r1 = result 1 at 100 ms), f = (150 - 100) / 100 = 0.5
    dec = [g3.parse_lanes(it["lanes"]) for it in off["items"]]
    x0 = g3.x_at(g3.ego_pair(dec[0], W, Y_REF)[0], Y_REF)
    x1 = g3.x_at(g3.ego_pair(dec[1], W, Y_REF)[0], Y_REF)
    xh = g3.x_at(g3.ego_pair(g3.parse_lanes(hud[3]["lanes"]), W, Y_REF)[0], Y_REF)
    assert hud[3]["video_ms"] == 150 and xh == pytest.approx(0.5 * (x0 + x1), abs=0.2)
    # frame 50 sees only result 0 (a single result is shown as is); the last frame (500) has reached result 4 (f clamped to 1)
    assert g3.parse_lanes(hud[1]["lanes"])[0][0, 0] == pytest.approx(dec[0][0][0, 0], abs=0.1)
    assert g3.parse_lanes(hud[-1]["lanes"])[0][0, 0] == pytest.approx(dec[4][0][0, 0], abs=0.1)
    # the smoother averages: result 1 (raw x 310 at the bottom) is the mean of raw 310 and the smoothed result 0 (300)
    assert dec[1][0][0, 0] == pytest.approx(305.0, abs=0.2)


def test_simulate_frames_before_first_result_are_empty_and_missing_raw_fails(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    d = json.loads(raw.read_text())
    del d["items"]["200"]
    raw.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit):
        lr.simulate(raw, run, "v2", tmp_path / "sim")
    s = lr.simulate(raw, run, "v2", tmp_path / "sim2", allow_missing=True)
    assert s["results"] == 4
    m = json.loads((tmp_path / "sim2" / "metrics.json").read_text())
    assert m["counts"]["results_missing_raw"] == 1
    with pytest.raises(SystemExit):
        lr.simulate(raw, run, "nope", tmp_path / "sim3")


def test_variants_registry_and_frame_before_any_result(tmp_path):
    assert "v2" in lr.VARIANTS
    run = _write_run(tmp_path / "run", [(1000, _lane_str(_line(300.0)) + "|" + _lane_str(_line(700.0)))], [0, 500, 1000, 1500])
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"items": {"1000": {"img_w": W, "img_h": H, "lanes": lr.encode_raw([_line(300.0), _line(700.0)])}}}), encoding="utf-8")
    lr.simulate(raw, run, "v2", tmp_path / "sim")
    hud = [json.loads(l)["lanes"] for l in (tmp_path / "sim" / "hud_lanes.jsonl").read_text().splitlines()]
    assert hud[0] == "" and hud[1] == "" and hud[2] != "" and hud[3] != ""            # nothing before the first result


# ---- compare-phone


def test_compare_phone_identical_lanes_pass_and_shifted_fail(tmp_path):
    run, raw, frames = _synthetic(tmp_path)
    sim = tmp_path / "sim"
    lr.simulate(raw, run, "v2", sim)
    off = json.loads((sim / "offline_run.json").read_text())
    phone = _write_run(tmp_path / "phone", [(it["video_ms"], it["lanes"]) for it in off["items"]], frames)
    s = lr.compare_phone(sim, phone)
    assert s["pass"] is True and all(v in (0.0, None) for v in s["rel_diff"].values())
    saved = json.loads((sim / "compare_phone.json").read_text())
    assert saved["params"]["rel_tol"] == 0.10 and saved["metrics_compared"] >= 3
    # a phone run whose lanes are all zig-zag: J1 (~39 px at 1640 wide) differs by far more than 10 % from the smooth simulation
    zz_l = [(300.0 + (12.0 if i % 2 else 0.0), 480.0 - 20.0 * i) for i in range(10)]
    zz_r = [(700.0 + (12.0 if i % 2 else 0.0), 480.0 - 20.0 * i) for i in range(10)]
    rows = [(t, _lane_str(zz_l) + "|" + _lane_str(zz_r)) for t in (0, 100, 200, 300, 400)]
    bad = _write_run(tmp_path / "bad", rows, frames)
    r = lr.compare_phone(sim, bad, out=tmp_path / "cmp_bad.json")
    assert r["pass"] is False and r["within_tol"]["J1"] is False


def test_relative_difference_edge_cases():
    assert lr._rel(1.05, 1.0, 0.1)["within_tol"] is True
    assert lr._rel(1.2, 1.0, 0.1)["within_tol"] is False
    assert lr._rel(0.0, 0.0, 0.1)["within_tol"] is True and lr._rel(0.1, 0.0, 0.1)["within_tol"] is False
    assert lr._rel(None, 1.0, 0.1)["within_tol"] is None


def test_cli_simulate_prints_one_json_line(tmp_path, capsys):
    run, raw, _ = _synthetic(tmp_path)
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "v2", "--out", str(tmp_path / "o")]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1 and json.loads(line[0])["cmd"] == "simulate"


# ---- crop / model input / decode / bitmap mapping


def test_crop_top_of_run_default_and_nested_key(tmp_path):
    assert lr.crop_top_of_run(tmp_path) == 0.17
    (tmp_path / "run.json").write_text(json.dumps({"settings": {"headless": {"lane_crop_top": 0.25}}}), encoding="utf-8")
    assert lr.crop_top_of_run(tmp_path) == 0.25


def test_lane_input_rows_is_half_up_round():
    top, ch = g3.app_crop(1920, 1080, 0.17)
    assert (top, ch) == (183, 690)
    assert lr.lane_input_rows(top, ch) == 183 + 316          # 270 * 690 / 590 = 315.76


def test_preprocess_is_bgr_over_255_nchw():
    pytest.importorskip("cv2")
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[..., 0] = 255                                          # blue channel only (cv2 images are BGR)
    x = lr.preprocess(img, 183, 690)
    assert x.shape == (1, 3, 320, 800) and x.dtype == np.float32
    assert np.allclose(x[0, 0], 1.0) and np.allclose(x[0, 1:], 0.0)


def test_infer_frame_maps_decoded_lanes_to_bitmap_pixels():
    pytest.importorskip("cv2")
    grid = 100
    loc = np.full((4, 72, grid), -30.0, dtype=np.float32)
    ex = np.zeros((4, 72, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 5.0, -5.0
    for r in (0, 1, 71):
        loc[1, r, 50] = 0.0
        ex[1, r] = (-5.0, 5.0)
    flat = np.concatenate([loc.reshape(-1), ex.reshape(-1)])[None]
    seen = {}

    def fake(x):
        seen["shape"] = x.shape
        return {"output": flat}

    img = np.zeros((H, W, 3), dtype=np.uint8)
    lanes = lr.infer_frame(fake, img, CTF)
    assert seen["shape"] == (1, 3, 320, 800)
    assert len(lanes) == 1 and len(lanes[0]) == 3
    u = 50 * 1639.0 / 99
    (x0, y0), (_, y1), (x2, y2) = lanes[0]
    assert x0 == pytest.approx(u * W / 1640.0, abs=1e-2) and x2 == pytest.approx(x0, abs=1e-2)
    assert y0 == pytest.approx(TOP + CH, abs=1e-2)                 # row 0 = CULane y 590 = bottom of the crop
    assert y2 == pytest.approx(TOP + 270.0 * CH / 590.0, abs=1e-2)  # row 71 = CULane y 270
    assert y0 > y1 > y2


def test_infer_grid_from_flat_output_length():
    assert lr.infer_grid({"o": np.zeros((1, 4 * 72 * 102))}) == 100
    with pytest.raises(ValueError):
        lr.infer_grid({"o": np.zeros(1000)})



# ---- amendment 4 candidates: L1 (curve output), L2 (lane_smooth v3), L1L2


def test_candidate_variants_are_registered_and_selectable_on_the_cli(tmp_path, capsys):
    assert {"v2", "L1", "L2", "L1L2"} <= set(lr.VARIANTS)
    run, raw, _ = _synthetic(tmp_path)
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "L2", "--out", str(tmp_path / "o")]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1 and json.loads(line[0])["variant"] == "L2"


@pytest.mark.parametrize("variant,x_second", [("L1", 305.0), ("L2", 305.37), ("L1L2", 305.37)])
def test_curve_variants_output_sampled_lanes_one_per_side(tmp_path, variant, x_second):
    run, raw, frames = _synthetic(tmp_path)
    out = tmp_path / "sim"
    s = lr.simulate(raw, run, variant, out)
    assert s["results"] == 5 and s["frames"] == 11 and s["variant"] == variant
    off = json.loads((out / "offline_run.json").read_text())
    assert off["params"]["variant"] == variant and len(off["items"]) == 5
    dec = [g3.parse_lanes(it["lanes"]) for it in off["items"]]
    for lanes in dec:
        assert len(lanes) == 2                                              # no duplicate lanes
        for ln in lanes:
            dy = -np.diff(ln[:, 1])                                         # parse_lanes orders by y descending
            assert np.all(dy > 0) and np.all(dy <= 10.11)                   # sampled every 10 px (1 decimal in lanes.csv format)
        assert lanes[0][0, 0] < W / 2 < lanes[1][0, 0]                      # left lane first
    # second result: the left lane moved 10 px; v2 averages it (305), the v3 filter takes 29/54 of the step at its first update (305.37)
    assert dec[1][0][0, 0] == pytest.approx(x_second, abs=0.3)
    hud = [json.loads(l) for l in (out / "hud_lanes.jsonl").read_text().splitlines()]
    assert [h["video_ms"] for h in hud] == frames
    m = json.loads((out / "metrics.json").read_text())
    assert m["params"]["variant"] == variant and m["counts"]["results_with_lanes"] == 5
    assert m["J1"] < 0.5 and m["J2"]["left"] == 0.0 and m["J2"]["right"] == 0.0     # straight lanes stay straight and stable


def test_l1l2_output_equals_l2(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    lr.simulate(raw, run, "L2", tmp_path / "a")
    lr.simulate(raw, run, "L1L2", tmp_path / "b")
    a = json.loads((tmp_path / "a" / "offline_run.json").read_text())["items"]
    b = json.loads((tmp_path / "b" / "offline_run.json").read_text())["items"]
    assert a == b
    assert (tmp_path / "a" / "hud_lanes.jsonl").read_text() == (tmp_path / "b" / "hud_lanes.jsonl").read_text()


def test_l2_holds_a_lost_lane_without_duplicating_it(tmp_path):
    # results 0 and 1 have both lanes, result 2 only the right one (left held), result 3 both again: always <= 2 lanes
    t_res = [0, 100, 200, 300]
    raw_items, rows = {}, []
    for k, t in enumerate(t_res):
        lanes = [_line(300.0), _line(700.0)] if k != 2 else [_line(700.0)]
        raw_items[str(t)] = {"img_w": W, "img_h": H, "lanes": lr.encode_raw(lanes)}
        rows.append((t, "|".join(_lane_str(l) for l in lanes)))
    run = _write_run(tmp_path / "run", rows, [0, 100, 200, 300])
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    lr.simulate(raw, run, "L2", tmp_path / "sim")
    off = json.loads((tmp_path / "sim" / "offline_run.json").read_text())["items"]
    assert [len(g3.parse_lanes(it["lanes"])) for it in off] == [2, 2, 2, 2]
    assert off[2]["lanes"].split("|")[0] == off[1]["lanes"].split("|")[0]            # the held left lane is unchanged


# ---- L3: lane_source=hud (decision lanes = HUD lanes) and the lane spacing cap 4

import lane_mirror as LM  # noqa: E402


def _synthetic_at(tmp_path, t_res, frames):
    """Like _synthetic with the lane results at t_res (ms) and the displayed frames at `frames`."""
    raw_items, lane_rows = {}, []
    for k, t in enumerate(t_res):
        left, right = _line(300.0 + 10.0 * k), _line(700.0)
        raw_items[str(t)] = {"img_w": W, "img_h": H, "lanes": lr.encode_raw([left, right])}
        lane_rows.append((t, _lane_str(left) + "|" + _lane_str(right)))
    run = _write_run(tmp_path / "run", lane_rows, frames)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    return run, raw


def test_l3_is_registered_with_hud_decision_source_and_cap_4():
    assert "L3" in lr.VARIANTS and lr.LANE_CAP_N == 4
    assert lr.VARIANTS["L3"].decision_source == "hud" and lr.VARIANTS["L3"].cap_n == 4
    assert lr.VARIANTS["v2"].decision_source == "last" and lr.VARIANTS["v2"].cap_n is None


def test_l3_decision_lanes_are_the_hud_lanes_of_the_result_frame(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2")
    lr.simulate(raw, run, "L3", tmp_path / "l3")
    v2 = json.loads((tmp_path / "v2" / "offline_run.json").read_text())
    l3 = json.loads((tmp_path / "l3" / "offline_run.json").read_text())
    hud = {}
    for line in (tmp_path / "l3" / "hud_lanes.jsonl").read_text().splitlines():
        d = json.loads(line)
        hud[d["video_ms"]] = d["lanes"]
    assert l3["params"]["decision_source"] == "hud" and v2["params"]["decision_source"] == "last"
    assert len(l3["items"]) == 5 and len(g3.read_offline_items(tmp_path / "l3" / "offline_run.json")) == 5
    for it in l3["items"]:
        assert it["lanes"] == hud[it["video_ms"]]                   # the HUD lanes at that frame, string for string
    assert l3["items"][0]["lanes"] == v2["items"][0]["lanes"]       # a single result is shown as it is
    # at result 1 (100 ms) v2 uses the new result (305 after smoothing); the HUD still shows the previous one (f = 0): lag of one interval
    x_v2 = g3.parse_lanes(v2["items"][1]["lanes"])[0][0, 0]
    x_l3 = g3.parse_lanes(l3["items"][1]["lanes"])[0][0, 0]
    assert x_v2 == pytest.approx(305.0, abs=0.2) and x_l3 == pytest.approx(300.0, abs=0.2)


def test_l3_metrics_decision_j3_is_the_hud_j3_and_v2_has_no_lane_gap(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2")
    lr.simulate(raw, run, "L3", tmp_path / "l3", window_min=(0.0, 0.02))
    v2 = json.loads((tmp_path / "v2" / "metrics.json").read_text())
    l3 = json.loads((tmp_path / "l3" / "metrics.json").read_text())
    assert l3["J3_decision"] == l3["J3"] and l3["J3"]["n"] > 0
    assert "lane_gap" not in v2 and l3["params"]["decision_source"] == "hud"
    # results every 2 frames (100 ms, frames 50 ms apart): none over the cap of 4
    assert l3["lane_gap"]["cap_n"] == 4 and l3["lane_gap"]["gaps"] == 4 and l3["lane_gap"]["gap_over_cap"] == 0
    assert l3["lane_gap"]["gap_frames_max"] == 2


def test_l3_lane_gap_is_limited_to_the_j3_window_by_default(tmp_path):
    run, raw, _ = _synthetic(tmp_path)                                # results at 0..400 ms: outside minutes 5-20
    lr.simulate(raw, run, "L3", tmp_path / "l3")
    g = json.loads((tmp_path / "l3" / "metrics.json").read_text())["lane_gap"]
    assert g["gaps"] == 0 and g["gap_over_cap"] == 0 and g["gap_over_cap_share"] is None


def test_l3_counts_phone_gaps_over_the_cap(tmp_path, capsys):
    run, raw = _synthetic_at(tmp_path, [0, 300, 600], list(range(0, 701, 50)))      # results every 6 frames
    s = lr.simulate(raw, run, "L3", tmp_path / "l3", window_min=(0.0, 0.02))
    g = json.loads((tmp_path / "l3" / "metrics.json").read_text())["lane_gap"]
    assert g["gaps"] == 2 and g["gap_over_cap"] == 2 and g["gap_over_cap_share"] == 1.0 and g["gap_frames_max"] == 6
    assert s["gap_over_cap"] == 2
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "L3", "--out", str(tmp_path / "cli"),
                    "--j3-from-min", "0", "--j3-to-min", "0.02"]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1 and json.loads(line[0])["gap_over_cap"] == 2


def test_lane_gap_stats_by_hand():
    frames = list(range(0, 1001, 50))
    res = [0, 100, 300, 550, 850]                                   # gaps of 2, 4, 5 and 6 frames
    g = lr.lane_gap_stats(res, frames)
    assert (g["gaps"], g["gap_over_cap"], g["gap_frames_max"]) == (4, 2, 6)
    assert g["gap_over_cap_share"] == pytest.approx(0.5) and g["gap_frames_median"] == pytest.approx(4.5)
    assert lr.lane_gap_stats(res, frames, cap_n=6)["gap_over_cap"] == 0
    assert lr.lane_gap_stats(res, frames, cap_n=1)["gap_over_cap"] == 4
    w = lr.lane_gap_stats(res, frames, window_ms=(100, 550))        # results 100, 300, 550: gaps 4 and 5
    assert (w["gaps"], w["gap_over_cap"]) == (2, 1)
    e = lr.lane_gap_stats([0], frames)
    assert e["gaps"] == 0 and e["gap_over_cap_share"] is None and e["gap_frames_max"] is None


# ---- lane_every_max: Python mirror of LaneSchedule.kt (same cases as LaneScheduleTest.kt)


def test_schedule_mirror_matches_the_kotlin_cases():
    assert LM.schedule_every_nth(22 / 3.6, 14.0) == 7
    assert LM.schedule_every_nth(60 / 3.6, 14.0) == 3
    assert LM.schedule_every_nth(100 / 3.6, 14.0) == 2
    assert LM.schedule_every_nth(0.0, 14.0) == 8 and LM.schedule_every_nth(0.2, 14.0) == 8
    assert LM.schedule_every_nth(None, 14.0) == 3 and LM.schedule_every_nth(10.0, 0.0) == 3
    assert LM.schedule_every_nth(10.0, float("nan")) == 3
    assert LM.schedule_with_policy(5, 100 / 3.6, 14.0) == 5 and LM.schedule_with_policy(3, 22 / 3.6, 14.0) == 7
    assert LM.schedule_with_policy(3, 22 / 3.6, 14.0, 4) == 4 and LM.schedule_with_policy(3, 22 / 3.6, 14.0, 8) == 7
    assert LM.schedule_with_policy(5, 100 / 3.6, 14.0, 4) == 4          # cap after the policy floor
    assert LM.schedule_with_policy(3, 100 / 3.6, 14.0, 4) == 3
    assert LM.schedule_with_policy(3, 0.0, 14.0, 6) == 6 and LM.schedule_with_policy(2, 100 / 3.6, 14.0, 2) == 2
    assert LM.schedule_with_policy(3, 22 / 3.6, 14.0, 0) == 7
    for bad in (1, 9, -1):
        with pytest.raises(ValueError):
            LM.schedule_capped(5, bad)

