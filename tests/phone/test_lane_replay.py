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



# ---- amendment 4b: C1 (row filter), O1 (occlusion), C1O1; metrics O_over and far_len

TRACKS_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted"
WIN = (0.0, 0.02)                                   # minutes: the synthetic runs last 500 ms


def _write_tracks(run: Path, rows):
    """rows = (video_ms | '', cls, conf, x1, y1, x2, y2, predicted)"""
    with open(run / "tracks.csv", "w", newline="") as f:
        f.write(TRACKS_HEADER + "\n")
        for i, (t, cls, conf, x1, y1, x2, y2, pred) in enumerate(rows):
            f.write(f"{i},{i},{t},{i},{cls},{conf},{x1},{y1},{x2},{y2},,,,0,0,,{pred}\n")
    return run / "tracks.csv"


def _custom(tmp_path, lanes_for, t_res, frames, tracks_rows=None):
    """Run + raw lanes where lane result k has the lanes lanes_for(k); optional tracks.csv."""
    raw_items, lane_rows = {}, []
    for k, t in enumerate(t_res):
        lanes = lanes_for(k)
        raw_items[str(t)] = {"img_w": W, "img_h": H, "lanes": lr.encode_raw(lanes)}
        lane_rows.append((t, "|".join(_lane_str(ln) for ln in lanes)))
    run = _write_run(tmp_path / "run", lane_rows, frames)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    if tracks_rows is not None:
        _write_tracks(run, tracks_rows)
    return run, raw


def _barred(x_bottom):
    """_line with three consecutive far rows (indices 6, 7, 8: y 360, 340, 320) 200 px to the right: a horizontal bar of the student."""
    ln = _line(x_bottom)
    for i in (6, 7, 8):
        ln[i] = (ln[i][0] + 200.0, ln[i][1])
    return ln


T_RES = [0, 100, 200, 300, 400]
FRAMES = list(range(0, 501, 50))
COVER_RIGHT_FAR = (0, "car", 0.9, 700.0, 245.0, 780.0, 355.0, 0)       # over the right lane (x 700..736) for y 245..355


def _items(sim: Path):
    return [g3.parse_lanes(it["lanes"]) for it in json.loads((sim / "offline_run.json").read_text())["items"]]


def _y_min(lane):
    return float(lane[:, 1].min())


def _left_right(lanes):
    lanes = sorted(lanes, key=lambda a: a[0, 0])
    assert len(lanes) == 2
    return lanes[0], lanes[1]


def test_amendment_4b_variants_are_registered_with_their_flags():
    assert {"C1", "O1", "C1O1"} <= set(lr.VARIANTS)
    assert (lr.VARIANTS["C1"].row_filter, lr.VARIANTS["C1"].occlusion) == (True, False)
    assert (lr.VARIANTS["O1"].row_filter, lr.VARIANTS["O1"].occlusion) == (False, True)
    assert (lr.VARIANTS["C1O1"].row_filter, lr.VARIANTS["C1O1"].occlusion) == (True, True)
    assert (lr.VARIANTS["v2"].row_filter, lr.VARIANTS["v2"].occlusion) == (False, False)
    assert all(lr.VARIANTS[v].decision_source == "last" for v in ("C1", "O1", "C1O1"))


# ---- tracks.csv boxes


def test_read_tracks_keeps_real_rows_only_and_picks_the_nearest_frame(tmp_path):
    p = _write_tracks(tmp_path, [(0, "car", 0.9, 1, 2, 3, 4, 0), (33, "car", 0.9, 5, 6, 7, 8, 1), (400, "truck", 0.8, 10, 20, 30, 40, 0),
                                 (400, "person", 0.6, 11, 21, 31, 41, 0), ("", "car", 0.9, 0, 0, 1, 1, 0)])
    tb = lr.read_tracks(p)
    assert tb.times == [0, 400]
    assert tb.boxes_at(0) == [(1.0, 2.0, 3.0, 4.0, 0.9, "car")]
    assert tb.boxes_at(100) == tb.frames[0] and tb.boxes_at(300) == tb.frames[400]
    assert tb.boxes_at(200) == tb.frames[0]                              # a tie goes to the earlier frame
    assert tb.boxes_at(-50) == tb.frames[0] and tb.boxes_at(10 ** 6) == tb.frames[400]
    assert len(tb.frames[400]) == 2 and tb.frames[400][1][5] == "person"  # classes are filtered later, by the O1 rule
    assert lr.TrackBoxes({}).boxes_at(5) == []


def test_read_tracks_missing_file_is_none_and_missing_columns_fail(tmp_path):
    assert lr.read_tracks(tmp_path / "nope.csv") is None
    (tmp_path / "bad.csv").write_text("video_ms,cls\n0,car\n")
    with pytest.raises(SystemExit):
        lr.read_tracks(tmp_path / "bad.csv")


# ---- O_over and far_len by hand


def test_row_samples_every_10_px_from_the_near_end():
    xs, ys = lr.row_samples([(10.0, 100.0), (20.0, 50.0)])
    assert list(ys) == [100.0, 90.0, 80.0, 70.0, 60.0, 50.0] and xs[1] == pytest.approx(12.0) and xs[-1] == pytest.approx(20.0)
    xs, ys = lr.row_samples([(10.0, 50.0), (20.0, 95.0)])               # any point order; the last sample never passes the far end
    assert list(ys) == [95.0, 85.0, 75.0, 65.0, 55.0]
    assert len(lr.row_samples([])[0]) == 0 and len(lr.row_samples([(1.0, 1.0)])[0]) == 1


def test_o_over_counts_by_hand():
    lane = [(100.0, 500.0 - 20.0 * i) for i in range(11)]                # y 500 .. 300: 21 samples
    car = (90.0, 390.0, 110.0, 420.0, 0.9, "car")                        # y 390, 400, 410, 420 inside
    assert lr.o_over_counts([lane], lr.vehicle_box_array([car])) == (4, 21)
    assert lr.o_over_counts([lane, lane], lr.vehicle_box_array([car])) == (8, 42)
    for b in ((90.0, 390.0, 110.0, 420.0, 0.9, "person"), (90.0, 390.0, 110.0, 420.0, 0.29, "car"), (200.0, 390.0, 300.0, 420.0, 0.9, "car")):
        assert lr.o_over_counts([lane], lr.vehicle_box_array([b])) == (0, 21)
    assert lr.o_over_counts([lane], lr.vehicle_box_array([])) == (0, 21) and lr.o_over_counts([[]], lr.vehicle_box_array([car])) == (0, 0)


def test_far_len_by_hand_and_row_rescale():
    y_ref = g3.app_crop(1000, 1080, CTF)[0] + 0.85 * g3.app_crop(1000, 1080, CTF)[1]            # 488.15
    r1 = _res(0, [[(300.0, 600.0), (300.0, 400.0)], [(700.0, 600.0), (700.0, 300.0)]], w=1000, h=1080)
    r2 = _res(100, [[(300.0, 600.0), (300.0, 480.0)], [(700.0, 600.0), (700.0, 300.0)]], w=1000, h=1080)
    assert 480.0 < y_ref < 600.0
    f = lr.far_len([r1, r2], CTF)
    assert (f["left_median"], f["right_median"], f["median"], f["n"]) == (pytest.approx(160.0), pytest.approx(300.0), pytest.approx(250.0), 4)
    r3 = _res(0, [[(300.0, 500.0), (300.0, 300.0)], [(700.0, 500.0), (700.0, 300.0)]], w=1000, h=540)    # 200 rows of a 540-row image
    assert lr.far_len([r3], CTF)["median"] == pytest.approx(400.0)                                    # = 400 rows at 1080
    e = lr.far_len([_res(0, [], w=1000, h=1080)], CTF)
    assert e["median"] is None and e["n"] == 0


# ---- C1 in the replay


def test_c1_cuts_the_lane_at_three_consecutive_bar_rows_where_v2_keeps_the_far_end(tmp_path):
    run, raw = _custom(tmp_path, lambda k: [_barred(300.0 + 10.0 * k), _line(700.0)], T_RES, FRAMES)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    lr.simulate(raw, run, "C1", tmp_path / "c1", window_min=WIN)
    for lanes in _items(tmp_path / "v2"):
        left, right = _left_right(lanes)
        assert _y_min(left) == pytest.approx(200.0, abs=1.0) and _y_min(right) == pytest.approx(200.0, abs=1.0)   # the cleaner drops the bar rows only
    for lanes in _items(tmp_path / "c1"):
        left, right = _left_right(lanes)
        assert _y_min(left) == pytest.approx(380.0, abs=1.0)            # stopped after the 3 bar rows (rows 6, 7, 8): last kept row 5 = y 380
        assert _y_min(right) == pytest.approx(200.0, abs=1.0)           # the clean lane is untouched
    m1 = json.loads((tmp_path / "c1" / "metrics.json").read_text())
    m0 = json.loads((tmp_path / "v2" / "metrics.json").read_text())
    assert m1["params"]["row_filter"] is True and m1["params"]["occlusion"] is False and m0["params"]["row_filter"] is False
    assert m1["far_len"]["left_median"] == pytest.approx(100.0 * 1080 / 720, abs=2.0)
    assert m0["far_len"]["left_median"] == pytest.approx(280.0 * 1080 / 720, abs=2.0)
    assert m1["far_len"]["right_median"] == pytest.approx(m0["far_len"]["right_median"], abs=0.5)


def test_c1_leaves_clean_lanes_equal_to_v2(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2")
    lr.simulate(raw, run, "C1", tmp_path / "c1")
    a = json.loads((tmp_path / "v2" / "offline_run.json").read_text())["items"]
    b = json.loads((tmp_path / "c1" / "offline_run.json").read_text())["items"]
    assert a == b


# ---- O1 in the replay


def test_o1_truncates_the_lane_under_the_vehicle_box_and_o_over_drops(tmp_path):
    run, raw = _custom(tmp_path, lambda k: [_line(300.0 + 10.0 * k), _line(700.0)], T_RES, FRAMES, [COVER_RIGHT_FAR])
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    lr.simulate(raw, run, "O1", tmp_path / "o1", window_min=WIN)
    for lanes in _items(tmp_path / "v2"):
        assert _y_min(_left_right(lanes)[1]) == pytest.approx(200.0, abs=1.0)
    for lanes in _items(tmp_path / "o1"):
        left, right = _left_right(lanes)
        assert _y_min(right) == pytest.approx(360.0, abs=1.0)           # rows 480 .. 360 stay (bottom edge of the box = 355)
        assert _y_min(left) == pytest.approx(200.0, abs=1.0)
    m0 = json.loads((tmp_path / "v2" / "metrics.json").read_text())
    m1 = json.loads((tmp_path / "o1" / "metrics.json").read_text())
    # v2: per frame 2 lanes x 29 samples, 11 of the right lane (y 350 .. 250) inside the box; O1: none
    assert m0["O_over"]["share"] == pytest.approx(11 / 58, abs=0.01) and m0["O_over"]["frames"] == 11 and m0["O_over"]["frames_with_boxes"] == 11
    assert m1["O_over"]["share"] == 0.0 and m1["O_over"]["points"] > 0
    assert m1["O_over"]["share"] <= 0.5 * m0["O_over"]["share"]
    assert m1["far_len"]["right_median"] == pytest.approx(120.0 * 1080 / 720, abs=2.0)
    assert m0["far_len"]["right_median"] == pytest.approx(280.0 * 1080 / 720, abs=2.0)
    assert m1["params"]["occlusion"] is True and m1["params"]["tracks"].endswith("tracks.csv") and m1["counts"]["tracks_frames"] == 1


def test_o1_uses_the_boxes_of_the_nearest_tracks_frame_to_each_result(tmp_path):
    far = (0, "car", 0.9, 900.0, 245.0, 950.0, 355.0, 0)                 # frame 0: a box away from both lanes
    over = (400, "car", 0.9, 700.0, 245.0, 780.0, 355.0, 0)              # frame 400: over the right lane
    run, raw = _custom(tmp_path, lambda k: [_line(300.0), _line(700.0)], T_RES, FRAMES, [far, over])
    lr.simulate(raw, run, "O1", tmp_path / "o1", window_min=WIN)
    ymins = [_y_min(_left_right(lanes)[1]) for lanes in _items(tmp_path / "o1")]
    # results at 0, 100, 200 (tie: the earlier frame) see frame 0; 300 and 400 see frame 400
    assert ymins[:3] == pytest.approx([200.0] * 3, abs=1.0) and ymins[3:] == pytest.approx([360.0] * 2, abs=1.0)


def test_o1_ignores_predicted_rows_and_non_vehicle_or_low_confidence_boxes(tmp_path):
    rows = [(0, "car", 0.9, 700.0, 245.0, 780.0, 355.0, 1), (0, "person", 0.9, 700.0, 245.0, 780.0, 355.0, 0),
            (0, "car", 0.29, 700.0, 245.0, 780.0, 355.0, 0), (0, "bicycle", 0.9, 700.0, 245.0, 780.0, 355.0, 0)]
    run, raw = _custom(tmp_path, lambda k: [_line(300.0), _line(700.0)], T_RES, FRAMES, rows)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    lr.simulate(raw, run, "O1", tmp_path / "o1", window_min=WIN)
    assert json.loads((tmp_path / "v2" / "offline_run.json").read_text())["items"] == json.loads((tmp_path / "o1" / "offline_run.json").read_text())["items"]
    m = json.loads((tmp_path / "o1" / "metrics.json").read_text())
    assert m["O_over"]["share"] == 0.0 and m["O_over"]["frames_with_boxes"] == 0 and m["counts"]["tracks_frames"] == 1


def test_o1_needs_tracks_csv_but_v2_does_not(tmp_path):
    run, raw, _ = _synthetic(tmp_path)
    for v in ("O1", "C1O1"):
        with pytest.raises(SystemExit):
            lr.simulate(raw, run, v, tmp_path / v)
    lr.simulate(raw, run, "C1", tmp_path / "c1")                         # C1 needs no boxes
    lr.simulate(raw, run, "v2", tmp_path / "v2")
    m = json.loads((tmp_path / "v2" / "metrics.json").read_text())
    assert m["O_over"]["share"] is None and m["O_over"]["frames"] == 0 and m["params"]["tracks"] is None
    assert m["far_len"]["median"] == pytest.approx(280.0 * 1080 / 720, abs=2.0)
    lr.simulate(raw, run, "O1", tmp_path / "o1", tracks_path=_write_tracks(tmp_path, [COVER_RIGHT_FAR]))   # --tracks outside the run dir


def test_c1o1_applies_both_and_the_cli_prints_the_new_metrics(tmp_path, capsys):
    run, raw = _custom(tmp_path, lambda k: [_barred(300.0), _line(700.0)], T_RES, FRAMES, [COVER_RIGHT_FAR])
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "C1O1", "--out", str(tmp_path / "o"),
                    "--j3-from-min", "0", "--j3-to-min", "0.02"]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1
    s = json.loads(line[0])
    assert s["variant"] == "C1O1" and s["O_over"] == 0.0 and s["far_len"] is not None
    for lanes in _items(tmp_path / "o"):
        left, right = _left_right(lanes)
        assert _y_min(left) == pytest.approx(380.0, abs=1.0) and _y_min(right) == pytest.approx(360.0, abs=1.0)


@pytest.mark.parametrize("variant", sorted(lr.VARIANTS))
def test_every_variant_writes_o_over_and_far_len(tmp_path, variant):
    run, raw = _custom(tmp_path, lambda k: [_line(300.0 + 10.0 * k), _line(700.0)], T_RES, FRAMES, [COVER_RIGHT_FAR])
    lr.simulate(raw, run, variant, tmp_path / "sim", window_min=WIN)
    m = json.loads((tmp_path / "sim" / "metrics.json").read_text())
    assert set(m["O_over"]) == {"share", "inside", "points", "frames", "frames_with_boxes"} and m["O_over"]["frames"] == 11
    assert m["O_over"]["share"] is not None and m["far_len"]["n"] > 0 and m["far_len"]["median"] > 0
    assert m["params"]["o_over"]["step_px"] == 10.0 and m["params"]["far_len_rows"] == 1080.0


# ---- amendment 5: SD2 / SD3 (wider decoder window, replayed from stored logits) and HS (HUD lane smoothing)

import base64  # noqa: E402


def _sd_logits():
    """Flat student logits (4 lanes x 72 rows x grid 100): lane 1 present on rows 0..11 with a skewed peak at cell 40, all else absent."""
    loc = np.full((4, 72, 100), -30.0, dtype=np.float32)
    ex = np.zeros((4, 72, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 5.0, -5.0
    prof = {38: np.log(0.25), 39: np.log(0.5), 40: 0.0, 41: np.log(1 / 3), 42: np.log(0.1)}
    for r in range(12):
        for c, v in prof.items():
            loc[1, r, c] = v
        ex[1, r] = (-5.0, 5.0)
    return np.concatenate([loc.reshape(-1), ex.reshape(-1)])


def _mean_cell(window):
    prof = {38: 0.25, 39: 0.5, 40: 1.0, 41: 1 / 3, 42: 0.1}
    cells = [c for c in prof if abs(c - 40) <= window]
    return sum(c * prof[c] for c in cells) / sum(prof[c] for c in cells)


def _x_bitmap(mean_cell):
    """Bitmap x of a decoded cell: CULane x = cell * 1639 / 99, scaled to the W-wide bitmap."""
    return mean_cell * 1639.0 / 99 * W / 1640.0


def _sd_run(tmp_path, with_logits=True, t_res=(0, 100, 200)):
    outputs = {"logits": _sd_logits()[None]}
    bitmap = LM.map_to_bitmap(LM.decode_ufldv2(outputs, 100), 0, TOP, W, CH)
    win = lr.compact_logits(outputs, 100)
    items = {str(t): {"img_w": W, "img_h": H, "lanes": lr.encode_raw(bitmap), **({"logits_win": win} if with_logits else {})} for t in t_res}
    run = _write_run(tmp_path / "run", [(t, _lane_str(bitmap[0])) for t in t_res], list(range(0, 251, 50)))
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"params": {}, "items": items}), encoding="utf-8")
    return run, raw


def test_amendment_5_variants_are_registered_with_their_settings():
    assert {"SD2", "SD3", "HS"} <= set(lr.VARIANTS)
    assert (lr.VARIANTS["SD2"].decode_window, lr.VARIANTS["SD3"].decode_window) == (2, 3)
    assert lr.VARIANTS["v2"].decode_window == 1 and lr.VARIANTS["v2"].hud_smooth is False
    assert lr.VARIANTS["HS"].hud_smooth is True and lr.VARIANTS["HS"].decode_window == 1
    assert all(lr.VARIANTS[v].decision_source == "last" for v in ("SD2", "SD3", "HS"))
    p = lr.build_parser()
    assert p.parse_args(["simulate", "--raw", "r", "--run", "d", "--variant", "SD3", "--out", "o"]).variant == "SD3"
    assert p.parse_args(["simulate", "--raw", "r", "--run", "d", "--variant", "HS", "--out", "o"]).variant == "HS"
    base = ["infer", "--run", "r", "--clip", "c", "--onnx", "o", "--out", "x"]
    assert p.parse_args(base).logits_run is False and p.parse_args(base + ["--logits-run"]).logits_run is True


def test_compact_logits_round_trip_decodes_like_the_full_logits_for_windows_1_to_3():
    rng = np.random.default_rng(7)
    loc = (rng.normal(size=(4, 72, 100)) * 3.0).astype(np.float32)
    ex = rng.normal(size=(4, 72, 2)).astype(np.float32)
    outputs = {"logits": np.concatenate([loc.reshape(-1), ex.reshape(-1)])[None]}
    win = lr.compact_logits(outputs, 100)
    assert win["half"] == 3 and len(win["present"]) == 4 * 72 and isinstance(win["vals"], str)
    back = lr.expand_logits(win)
    assert back.dtype == np.float32 and back.size == 4 * 72 * 102
    for w in (1, 2, 3):
        assert LM.decode_ufldv2({"logits": back}, 100, window=w) == LM.decode_ufldv2(outputs, 100, window=w)


def test_compact_logits_at_the_grid_edges_and_absent_rows():
    loc = np.full((4, 72, 100), -30.0, dtype=np.float32)
    ex = np.zeros((4, 72, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 5.0, -5.0
    for r, c in ((0, 0), (1, 99), (2, 1)):
        loc[0, r, c] = 0.0
        loc[0, r, min(c + 1, 99)] = -0.5
        ex[0, r] = (-5.0, 5.0)
    loc[3, 5, 50] = 7.0                                                     # an absent row never reaches the decoder
    outputs = {"logits": np.concatenate([loc.reshape(-1), ex.reshape(-1)])[None]}
    back = lr.expand_logits(lr.compact_logits(outputs, 100))
    for w in (1, 2, 3):
        assert LM.decode_ufldv2({"logits": back}, 100, window=w) == LM.decode_ufldv2(outputs, 100, window=w)


def test_decode_item_windows_missing_logits_and_full_logits_item():
    outputs = {"logits": _sd_logits()[None]}
    item = {"logits_win": lr.compact_logits(outputs, 100)}
    ref = {w: LM.map_to_bitmap(LM.decode_ufldv2(outputs, 100, window=w), 0, TOP, W, CH) for w in (1, 2, 3)}
    for w in (1, 2, 3):
        assert lr.decode_item(item, w, W, H, CTF) == ref[w]
    assert ref[1][0][0][0] > ref[2][0][0][0]                                # the wider window moves this skewed row
    assert lr.decode_item({"lanes": ""}, 2, W, H, CTF) is None             # decoded points only
    with pytest.raises(SystemExit):
        lr.decode_item(item, 4, W, H, CTF)                                  # wider than the stored cells
    full = {"logits_b64": base64.b64encode(_sd_logits().astype("<f4").tobytes()).decode("ascii")}
    assert lr.decode_item(full, 3, W, H, CTF) == ref[3]


def test_infer_frame_ex_returns_outputs_grid_and_decodes_with_the_window():
    pytest.importorskip("cv2")
    flat = _sd_logits()[None]
    img = np.zeros((H, W, 3), dtype=np.uint8)
    lanes1, outputs, g = lr.infer_frame_ex(lambda x: {"output": flat}, img, CTF)
    assert g == 100 and outputs["output"] is flat
    lanes2, _, _ = lr.infer_frame_ex(lambda x: {"output": flat}, img, CTF, window=2)
    assert lanes1[0][0][0] == pytest.approx(_x_bitmap(_mean_cell(1)), abs=0.01)
    assert lanes2[0][0][0] == pytest.approx(_x_bitmap(_mean_cell(2)), abs=0.01)
    assert lr.infer_frame(lambda x: {"output": flat}, img, CTF) == lanes1


@pytest.mark.parametrize("variant,window", [("SD2", 2), ("SD3", 3)])
def test_sd_variants_decode_the_stored_logits_with_the_wider_window(tmp_path, variant, window):
    run, raw = _sd_run(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    s = lr.simulate(raw, run, variant, tmp_path / "sd", window_min=WIN)
    assert s["variant"] == variant and s["sd_replayable"] is True
    x_v2 = [g3.parse_lanes(it["lanes"])[0][0, 0] for it in json.loads((tmp_path / "v2" / "offline_run.json").read_text())["items"]]
    x_sd = [g3.parse_lanes(it["lanes"])[0][0, 0] for it in json.loads((tmp_path / "sd" / "offline_run.json").read_text())["items"]]
    assert x_v2 == pytest.approx([_x_bitmap(_mean_cell(1))] * 3, abs=0.3)
    assert x_sd == pytest.approx([_x_bitmap(_mean_cell(window))] * 3, abs=0.3)
    assert x_v2[0] - x_sd[0] > 0.8                                          # the skewed row moves by ~1.2 px
    m = json.loads((tmp_path / "sd" / "metrics.json").read_text())
    assert m["params"]["decode_window"] == window and m["params"]["hud_smooth"] is False
    assert m["sd"]["replayable"] is True and m["sd"]["results_with_logits"] == 3 and m["sd"]["results_without_logits"] == 0
    assert "sd" not in json.loads((tmp_path / "v2" / "metrics.json").read_text())
    assert json.loads((tmp_path / "v2" / "metrics.json").read_text())["params"]["decode_window"] == 1


def test_sd_on_a_raw_json_with_decoded_points_only_says_so_and_keeps_window_1(tmp_path):
    run, raw = _sd_run(tmp_path, with_logits=False)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    s = lr.simulate(raw, run, "SD2", tmp_path / "sd", window_min=WIN)
    assert s["sd_replayable"] is False
    m = json.loads((tmp_path / "sd" / "metrics.json").read_text())
    assert m["sd"]["replayable"] is False and m["sd"]["results_with_logits"] == 0 and m["sd"]["results_without_logits"] == 3
    assert "cannot be replayed" in m["sd"]["note"] and "--logits-run" in m["sd"]["note"]
    assert (json.loads((tmp_path / "v2" / "offline_run.json").read_text())["items"]
            == json.loads((tmp_path / "sd" / "offline_run.json").read_text())["items"])


def test_sd_with_logits_on_some_results_only_is_reported_as_partial(tmp_path):
    run, raw = _sd_run(tmp_path)
    d = json.loads(raw.read_text())
    del d["items"]["100"]["logits_win"]
    raw.write_text(json.dumps(d), encoding="utf-8")
    lr.simulate(raw, run, "SD2", tmp_path / "sd", window_min=WIN)
    m = json.loads((tmp_path / "sd" / "metrics.json").read_text())["sd"]
    assert m["replayable"] is False and (m["results_with_logits"], m["results_without_logits"]) == (2, 1) and "partly" in m["note"]


def test_hs_variant_smooths_what_the_hud_draws_with_the_mirror_of_the_kotlin_smoother():
    crop = lr.Crop(0, TOP, W, CH, W, H)
    hs, base = lr.VARIANTS["HS"](), lr.VARIANTS["v2"]()
    assert hs.hud_at(0) == []                                               # nothing before the first result
    for v in (hs, base):
        v.on_result([_line(300.0), _line(700.0)], 0, crop)
        v.on_result([_line(310.0), _line(700.0)], 100, crop)
    ref = LM.LaneHudSmootherMirror()
    for t in (120, 150, 180):
        want = ref.smooth(base.hud_at(t), t, float(W), float(TOP), float(CH))
        got = hs.hud_at(t)
        assert got == want
        assert len(got) == 2 and all(len(ln) == 8 for ln in got)
        assert all(q[1] < p[1] for ln in got for p, q in zip(ln, ln[1:]))      # near -> far


def test_hs_changes_the_hud_only_decisions_and_metrics_of_the_lane_results_stay_v2s(tmp_path):
    run, raw, frames = _synthetic(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=WIN)
    s = lr.simulate(raw, run, "HS", tmp_path / "hs", window_min=WIN)
    assert s["variant"] == "HS" and "sd_replayable" not in s
    a = json.loads((tmp_path / "v2" / "offline_run.json").read_text())["items"]
    b = json.loads((tmp_path / "hs" / "offline_run.json").read_text())["items"]
    assert a == b                                                           # decision lanes: unchanged
    m0 = json.loads((tmp_path / "v2" / "metrics.json").read_text())
    m1 = json.loads((tmp_path / "hs" / "metrics.json").read_text())
    for k in ("J1", "J2", "J3_decision", "stability", "O_over", "far_len"):
        assert m1[k] == m0[k], k
    assert m1["params"]["hud_smooth"] is True and m0["params"]["hud_smooth"] is False and "sd" not in m1
    h0 = [json.loads(l) for l in (tmp_path / "v2" / "hud_lanes.jsonl").read_text().splitlines()]
    h1 = [json.loads(l) for l in (tmp_path / "hs" / "hud_lanes.jsonl").read_text().splitlines()]
    assert [h["video_ms"] for h in h1] == frames == [h["video_ms"] for h in h0]
    assert h1[0]["lanes"] != ""                                              # frame 0 shows the first result, drawn through 8 levels
    assert any(a_["lanes"] != b_["lanes"] for a_, b_ in zip(h0, h1))         # the drawn lanes are not v2's
    for h in h1:
        for ln in g3.parse_lanes(h["lanes"]):
            assert len(ln) == 8
    assert m1["J3"]["n"] > 0


def test_cli_simulate_hs_and_sd2_print_one_json_line(tmp_path, capsys):
    run, raw, _ = _synthetic(tmp_path)
    for v in ("HS", "SD2"):
        assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", v, "--out", str(tmp_path / v)]) == 0
        line = capsys.readouterr().out.strip().splitlines()
        assert len(line) == 1 and json.loads(line[0])["variant"] == v


# ---- amendment 6: VP variant (lane_vp=on), --vp-params, the lead box of tracks.csv

VP_VX, VP_VY = 500.0, 240.0                # 1000 x 720 image: 0.30 H = 216 <= 240 <= 0.60 H = 432


def _vp_lane(s, dx=0.0, rows=range(480, 299, -20)):
    """Lane through the vanishing point (500, 240): x = 500 + dx + s * (y - 240), rows 480..300 (inside the lane crop 122..481)."""
    return [(VP_VX + dx + s * (y - VP_VY), float(y)) for y in rows]


VP_VERTICAL = [(100.0, float(y)) for y in range(480, 299, -20)]


def _vp_lanes():
    return [_vp_lane(-0.8), _vp_lane(0.8), VP_VERTICAL]


def _vp_run(tmp_path, n=12, step=100, lead_rows=None, name="run"):
    """n lane results every `step` ms (the same three lanes: left / right through the VP and a vertical one at x = 100), frames every 50 ms;
    lead_rows = tracks.csv rows (video_ms, is_lead, x1, y1, x2, y2, predicted) or None for no tracks.csv."""
    t_res = [step * k for k in range(n)]
    frames = list(range(0, t_res[-1] + step, 50))
    lanes = _vp_lanes()
    raw_items = {str(t): {"img_w": W, "img_h": H, "lanes": lr.encode_raw(lanes)} for t in t_res}
    run = _write_run(tmp_path / name, [(t, "|".join(_lane_str(ln) for ln in lanes)) for t in t_res], frames)
    raw = tmp_path / f"{name}_raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    if lead_rows is not None:
        _write_leads(run, lead_rows)
    return run, raw


def _write_leads(run: Path, rows):
    """tracks.csv with is_lead: rows = (video_ms, is_lead, x1, y1, x2, y2, predicted)."""
    with open(run / "tracks.csv", "w", newline="") as f:
        f.write(TRACKS_HEADER + "\n")
        for i, (t, lead, x1, y1, x2, y2, pred) in enumerate(rows):
            f.write(f"{i},{i},{t},{i},car,0.9,{x1},{y1},{x2},{y2},,,,0,{lead},,{pred}\n")
    return run / "tracks.csv"


def _lane_counts(sim: Path):
    return [len(g3.parse_lanes(it["lanes"])) for it in json.loads((sim / "offline_run.json").read_text())["items"]]


def _min_y_of_ego_lanes(items):
    """Smallest y over the points of the lanes right of x = 150 (the left / right lanes through the VP, not the vertical one at x = 100)."""
    out = []
    for lanes in items:
        ys = [float(ln[:, 1].min()) for ln in lanes if float(ln[:, 0].mean()) > 150.0]
        out.append(min(ys) if ys else None)
    return out


def test_vp_variant_is_registered_and_vp_params_are_parsed():
    assert "VP" in lr.VARIANTS and lr.VARIANTS["VP"].vp_filter is True
    assert not getattr(lr.VARIANTS["v2"], "vp_filter", False)
    assert lr.parse_vp_params("60,6,0.9,2.6") == {"tol_vp_px": 60.0, "tol_j_px": 6.0, "min_width_ratio": 0.9, "max_width_ratio": 2.6}
    assert lr.parse_vp_params(" 45 , 4.5 , 0.8 , 3 ")["max_width_ratio"] == 3.0
    for bad in ("60,6,0.9", "a,b,c,d", "0,6,0.9,2.6", "60,-1,0.9,2.6", "60,6,2.6,0.9", "60,6,0.9,2.6,1"):
        with pytest.raises(SystemExit):
            lr.parse_vp_params(bad)


def test_vp_variant_passes_lanes_until_the_estimate_is_established_then_drops_the_lane_off_the_vp():
    v = lr.VARIANTS["VP"]()
    crop = lr.Crop(0, TOP, W, CH, W, H)
    lanes = _vp_lanes()
    for k in range(4):
        v.on_result(lanes, 100 * k, crop)                                       # fallback VP only: nothing is filtered
    assert v.results_filtered == 0 and v.established_at is None and v.reasons["vp"] == 0
    out = v.on_result(lanes, 400, crop)
    assert sum(1 for ln in out if np.mean([p[0] for p in ln]) > 150.0) == 2     # the ego pair left / right of the VP survives
    assert v.reasons["vp"] == 1 and v.results == 5 and v.results_filtered == 1 and v.established_at == 4
    assert v.estimator.vp() == pytest.approx((VP_VX, VP_VY), abs=1e-3)
    s = v.vp_summary()
    assert s["lanes_in"] == 3 and s["lanes_out"] == 2 and s["vp_accepted"] == 5 and s["params"]["tol_vp_px"] == 60.0


ZERO_REASONS = {k: 0 for k in LM.PLAUS_REASONS}


def test_vp_on_a_synthetic_image_coordinate_pair_is_not_dropped():
    v = lr.VARIANTS["VP"]()
    crop = lr.Crop(0, TOP, W, CH, W, H)
    pair = [_vp_lane(-0.8), _vp_lane(0.8)]
    outs = [v.on_result(pair, 100 * k, crop) for k in range(12)]
    assert [len(o) for o in outs] == [2] * 12
    assert v.established_at == 4 and v.results_filtered == 8
    assert v.reasons == ZERO_REASONS and v.lanes_in == v.lanes_out == 16
    vx, vy = v.estimator.vp()
    assert 0.30 * H <= vy <= 0.60 * H and (vx, vy) == pytest.approx((VP_VX, VP_VY), abs=1e-3)


def _bad_left():
    """Left lane through the VP with its two nearest rows 120 px to the right (19 rows, 480 .. 300)."""
    lane = _vp_lane(-0.8, rows=range(480, 299, -10))
    return [((x + 120.0) if i < 2 else x, y) for i, (x, y) in enumerate(lane)]


def test_vp_estimator_sees_the_cleaned_ego_pair_not_the_raw_one():
    crop = lr.Crop(0, TOP, W, CH, W, H)
    bad, right = _bad_left(), _vp_lane(0.8, rows=range(480, 299, -10))
    raw_est = LM.VanishingPointMirror(W, H)
    left, right_raw = LM.plausibility_ego_pair([bad, right], float(W), LM.PLAUS_Y_REF_FRAC * H)
    for _ in range(6):
        raw_est.update(left, right_raw)
    # the outliers tilt the line of the lower 40 % of the raw lane: the raw pair does not give the VP
    assert not (raw_est.is_established() and abs(raw_est.vp()[1] - VP_VY) < 5.0)
    v = lr.VARIANTS["VP"]()
    for k in range(7):
        v.on_result([bad, right], 100 * k, crop)
    assert v.estimator.is_established()
    assert v.estimator.vp() == pytest.approx((VP_VX, VP_VY), abs=1e-3)       # the cleaner removed the outliers before the estimator
    assert v.reasons == ZERO_REASONS and v.lanes_in == v.lanes_out == 6


def test_vp_plausibility_judges_the_cleaned_lanes():
    crop = lr.Crop(0, TOP, W, CH, W, H)
    adj = _vp_lane(1.5, dx=40.0, rows=range(480, 299, -10))                  # 40 px from the VP: stays
    barred = adj[:17] + [(x + 100.0, y) for x, y in adj[17:]]                  # a bar on the two far rows
    assert LM.quadratic_rms(barred) > LM.PLAUS_TOL_J_PX                       # the raw lane would be dropped by the jitter rule
    v = lr.VARIANTS["VP"]()
    for k in range(7):
        v.on_result([_vp_lane(-0.8), _vp_lane(0.8), barred], 100 * k, crop)
    assert v.reasons == ZERO_REASONS and v.lanes_in == v.lanes_out == 9


def test_vp_variant_filters_the_lanes_of_the_simulation_and_leaves_the_first_results_alone(tmp_path):
    run, raw = _vp_run(tmp_path)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=(0.0, 0.03))
    s = lr.simulate(raw, run, "VP", tmp_path / "vp", window_min=(0.0, 0.03))
    assert s["variant"] == "VP" and s["vp_reasons"]["vp"] == 8                  # the vertical lane of results 4..11
    assert _lane_counts(tmp_path / "v2") == [3] * 12
    # results 4..11 are filtered; LaneSmoother v2 still holds the vertical lane 400 ms after its last result (t = 300): gone from t = 800 (result 8)
    assert _lane_counts(tmp_path / "vp") == [3] * 8 + [2] * 4
    m = json.loads((tmp_path / "vp" / "metrics.json").read_text())
    assert m["params"]["variant"] == "VP" and m["params"]["vp_filter"] is True
    assert m["vp"]["results"] == 12 and m["vp"]["results_filtered"] == 8 and m["vp"]["established_at_result"] == 4
    assert m["vp"]["reasons"] == {"vp": 8, "jitter": 0, "width": 0, "lead_truncated": 0, "lead_empty": 0}
    assert m["vp"]["lanes_in"] == 24 and m["vp"]["lanes_out"] == 16
    assert m["vp"]["vp"] == pytest.approx([VP_VX, VP_VY], abs=1e-3) and m["vp"]["vp_mad"] == pytest.approx([0.0, 0.0], abs=1e-3)
    assert m["vp"]["lead_boxes"] is None and m["counts"]["lane_results"] == 12
    assert "vp" not in json.loads((tmp_path / "v2" / "metrics.json").read_text())
    assert json.loads((tmp_path / "v2" / "metrics.json").read_text())["params"]["vp_filter"] is False


def test_vp_params_change_what_is_filtered(tmp_path):
    run, raw = _vp_run(tmp_path)
    wide = lr.simulate(raw, run, "VP", tmp_path / "wide", window_min=(0.0, 0.03), vp_params=lr.parse_vp_params("1000,6,0.9,2.6"))
    assert wide["vp_reasons"]["vp"] == 0 and _lane_counts(tmp_path / "wide") == [3] * 12          # tolerance 1000 px: nothing is off the VP
    # ego width 595 px against the car-width corridor 446 px (ratio 1.33): minw 1.5 drops the pair of every filtered result
    narrow = lr.simulate(raw, run, "VP", tmp_path / "narrow", window_min=(0.0, 0.03), vp_params=lr.parse_vp_params("60,6,1.5,2.6"))
    assert narrow["vp_reasons"]["width"] == 16 and narrow["vp_reasons"]["vp"] == 8
    m = json.loads((tmp_path / "narrow" / "metrics.json").read_text())
    assert m["vp"]["params"]["min_width_ratio"] == 1.5 and m["vp"]["params"]["tol_j_px"] == 6.0
    with pytest.raises(SystemExit):
        lr.simulate(raw, run, "v2", tmp_path / "bad", vp_params=lr.parse_vp_params("60,6,0.9,2.6"))


def test_read_leads_nearest_frame_and_missing_pieces(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    assert lr.read_leads(run / "tracks.csv") is None
    _write_leads(run, [(0, 0, 1, 2, 3, 4, 0), (0, 1, 400, 250, 600, 360, 0), (100, 0, 1, 2, 3, 4, 0), (200, 1, 10, 20, 30, 40, 1)])
    leads = lr.read_leads(run / "tracks.csv")
    assert leads.times == [0, 100, 200]
    assert leads.lead_at(0) == (400.0, 250.0, 600.0, 360.0, 0.9, "car")
    assert leads.lead_at(30) == (400.0, 250.0, 600.0, 360.0, 0.9, "car")
    assert leads.lead_at(50) == (400.0, 250.0, 600.0, 360.0, 0.9, "car")          # tie 0 / 100: the earlier frame
    assert leads.lead_at(70) is None and leads.lead_at(100) is None                 # frame 100 has rows but no lead
    assert leads.lead_at(5000) == (10.0, 20.0, 30.0, 40.0, 0.9, "car")             # a predicted lead is still the lead
    assert lr.LeadBoxes({}).lead_at(10) is None
    (run / "tracks.csv").write_text("video_ms,cls\n0,car\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        lr.read_leads(run / "tracks.csv")


def test_vp_variant_cuts_the_lanes_at_the_lead_box_of_the_nearest_tracks_frame(tmp_path):
    # lead box over the ego column (x 400..600, y 250..360): points of the left / right lane with y < 360 and x inside go, with everything above
    lead = [(100 * k, 1, 400, 250, 600, 360, 0) for k in range(12)]
    run, raw = _vp_run(tmp_path, lead_rows=lead)
    lr.simulate(raw, run, "v2", tmp_path / "v2", window_min=(0.0, 0.03))
    s = lr.simulate(raw, run, "VP", tmp_path / "vp", window_min=(0.0, 0.03))
    assert s["vp_reasons"] == {"vp": 8, "jitter": 0, "width": 0, "lead_truncated": 16, "lead_empty": 0}
    top_v2 = _min_y_of_ego_lanes(_items(tmp_path / "v2"))
    top_vp = _min_y_of_ego_lanes(_items(tmp_path / "vp"))
    assert all(y == pytest.approx(300.0, abs=2.0) for y in top_v2)
    assert all(y == pytest.approx(300.0, abs=2.0) for y in top_vp[:4])              # results 0..3: not filtered yet
    assert all(y >= 355.0 for y in top_vp[4:])                                       # cut at the box bottom (360): rows 480..360 stay
    m = json.loads((tmp_path / "vp" / "metrics.json").read_text())
    assert m["vp"]["lead_boxes"] == str(run / "tracks.csv") and m["vp"]["lead_frames"] == 12


def test_vp_variant_without_a_lead_row_or_without_tracks_truncates_nothing(tmp_path):
    no_lead = [(100 * k, 0, 400, 250, 600, 360, 0) for k in range(12)]
    run, raw = _vp_run(tmp_path, lead_rows=no_lead, name="a")
    s = lr.simulate(raw, run, "VP", tmp_path / "a_vp", window_min=(0.0, 0.03))
    assert s["vp_reasons"]["lead_truncated"] == 0
    run2, raw2 = _vp_run(tmp_path, name="b")
    s2 = lr.simulate(raw2, run2, "VP", tmp_path / "b_vp", window_min=(0.0, 0.03))
    assert s2["vp_reasons"]["lead_truncated"] == 0 and s2["vp_reasons"]["vp"] == 8
    # an explicit --tracks file overrides <run>/tracks.csv
    far = tmp_path / "far"
    far.mkdir()
    _write_leads(far, [(100 * k, 1, 400, 250, 600, 360, 0) for k in range(12)])
    s3 = lr.simulate(raw2, run2, "VP", tmp_path / "b_vp2", window_min=(0.0, 0.03), tracks_path=far / "tracks.csv")
    assert s3["vp_reasons"]["lead_truncated"] == 16


def test_cli_simulate_vp_with_vp_params_prints_one_json_line(tmp_path, capsys):
    run, raw = _vp_run(tmp_path)
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "VP", "--vp-params", "45,5,0.8,3.0",
                    "--out", str(tmp_path / "o"), "--j3-from-min", "0", "--j3-to-min", "0.03"]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1
    s = json.loads(line[0])
    assert s["variant"] == "VP" and s["vp_reasons"]["vp"] == 8
    m = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert m["vp"]["params"]["tol_vp_px"] == 45.0 and m["vp"]["params"]["min_width_ratio"] == 0.8 and m["vp"]["params"]["max_width_ratio"] == 3.0
    with pytest.raises(SystemExit):
        lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "VP", "--vp-params", "45,5", "--out", str(tmp_path / "o2")])
    with pytest.raises(SystemExit):
        lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "v2", "--vp-params", "45,5,0.8,3", "--out", str(tmp_path / "o3")])


# ---- amendment 6: VL variant (VP + the virtual-lane display fallback), VirtualFallbackMirror, --vl-cal


def _fb():
    return lr.VirtualFallbackMirror()


def _showing_fb():
    f = _fb()
    f.update(100, False)
    f.update(401, False)
    assert f.shown
    return f


def test_virtual_fallback_constants_and_loss_threshold():
    f = _fb()
    assert (f.lost_ms, f.back_ms, f.fade_ms) == (300, 200, 300)
    assert f.update(100, False) == 0.0
    assert f.update(250, False) == 0.0
    assert f.update(400, False) == 0.0 and not f.shown          # exactly 300 ms: not yet
    assert f.update(401, False) == 1.0 and f.shown               # 301 ms
    assert f.update(900, False) == 1.0
    ok = _fb()
    assert all(ok.update(t, True) == 0.0 for t in range(0, 5000, 33)) and not ok.shown


def test_virtual_fallback_short_loss_is_forgotten():
    f = _fb()
    f.update(0, False)
    assert f.update(250, False) == 0.0
    assert f.update(260, True) == 0.0
    f.update(300, False)
    assert f.update(600, False) == 0.0
    assert f.update(601, False) == 1.0


def test_virtual_fallback_fades_over_300_ms_after_200_ms_back():
    f = _showing_fb()
    assert f.update(1000, True) == 1.0
    assert f.update(1199, True) == 1.0
    assert f.update(1200, True) == 1.0                           # the fade starts at alpha 1
    assert f.update(1350, True) == pytest.approx(0.5)
    assert f.update(1400, True) == pytest.approx(1.0 / 3.0)
    assert f.shown
    assert f.update(1500, True) == 0.0 and not f.shown
    assert f.update(1600, True) == 0.0


def test_virtual_fallback_losses_during_the_wait_and_the_fade():
    f = _showing_fb()
    f.update(1000, True)
    f.update(1150, True)
    assert f.update(1160, False) == 1.0                          # the 150 ms are void
    f.update(1170, True)
    assert f.update(1369, True) == 1.0
    assert f.update(1370, True) == 1.0
    assert f.update(1520, True) == pytest.approx(0.5)
    g = _showing_fb()
    g.update(1000, True)
    g.update(1200, True)
    assert g.update(1350, True) == pytest.approx(0.5)
    assert g.update(1360, False) == 1.0                          # lost during the fade: snaps back to full
    g.update(1400, True)
    assert g.update(1599, True) == 1.0
    assert g.update(1600, True) == 1.0
    assert g.update(1900, True) == 0.0


def test_virtual_fallback_after_the_fade_a_new_loss_needs_300_ms_again_and_reset():
    f = _showing_fb()
    f.update(1000, True)
    f.update(1200, True)
    assert f.update(1500, True) == 0.0
    assert f.update(1600, False) == 0.0
    assert f.update(1900, False) == 0.0
    assert f.update(1901, False) == 1.0
    f.reset()
    assert not f.shown and f.update(5000, True) == 0.0
    with pytest.raises(ValueError):
        lr.VirtualFallbackMirror(fade_ms=0)


def test_vl_variant_is_registered_and_inherits_the_vp_filter():
    assert "VL" in lr.VARIANTS and lr.VARIANTS["VL"].vp_filter is True and lr.VARIANTS["VL"].virtual_fallback is True
    assert not getattr(lr.VARIANTS["VP"], "virtual_fallback", False)
    assert issubclass(lr.VARIANTS["VL"], lr.VARIANTS["VP"])


VL_CAL = {"vp_x": 500.0, "vp_y": 240.0, "x_left": 300.0, "x_right": 700.0, "image_w": 1000, "image_h": 720, "created": 1700000000000}


def test_parse_vl_cal_json_text_file_and_errors(tmp_path):
    got = lr.parse_vl_cal(json.dumps(VL_CAL))
    assert got["x_left"] == 300.0 and got["image_w"] == 1000 and got["image_h"] == 720 and got["created"] == 1700000000000
    f = tmp_path / "cal.json"
    f.write_text(json.dumps(VL_CAL), encoding="utf-8")
    assert lr.parse_vl_cal(str(f)) == got
    assert lr.parse_vl_cal(json.dumps({k: v for k, v in VL_CAL.items() if k != "created"}))["created"] is None
    bad = [
        "not json {", str(tmp_path / "missing.json"), "{]", "[1, 2]",
        json.dumps({k: v for k, v in VL_CAL.items() if k != "x_right"}),
        json.dumps({**VL_CAL, "x_left": 700.0}),                    # x_left must be left of x_right
        json.dumps({**VL_CAL, "vp_y": 720.0}),                      # the VP row must be above the bottom row
        json.dumps({**VL_CAL, "image_w": 1000.5}),
        json.dumps({**VL_CAL, "image_h": 0}),
        json.dumps({**VL_CAL, "vp_x": "a"}),
    ]
    for b in bad:
        with pytest.raises(SystemExit):
            lr.parse_vl_cal(b)


def test_scale_calibration_scales_x_with_w_and_y_with_h():
    c = lr.parse_vl_cal(json.dumps(VL_CAL))
    assert lr.scale_calibration(c, 1000, 720) is c
    s = lr.scale_calibration(c, 500, 360)
    assert (s["vp_x"], s["vp_y"], s["x_left"], s["x_right"], s["image_w"], s["image_h"]) == (250.0, 120.0, 150.0, 350.0, 500, 360)


def _vl_run(tmp_path, present, step=100, name="vl", frame_step=50):
    """One lane result every `step` ms: the three VP lanes where present[k], none where not; frames every `frame_step` ms to one step past the last result."""
    t_res = [step * k for k in range(len(present))]
    frames = list(range(0, t_res[-1] + step + 1, frame_step))
    rows, raw_items = [], {}
    for t, ok in zip(t_res, present):
        lanes = _vp_lanes() if ok else []
        rows.append((t, "|".join(_lane_str(ln) for ln in lanes)))
        raw_items[str(t)] = {"img_w": W, "img_h": H, "lanes": lr.encode_raw(lanes)}
    run = _write_run(tmp_path / name, rows, frames)
    raw = tmp_path / f"{name}_raw.json"
    raw.write_text(json.dumps({"params": {}, "items": raw_items}), encoding="utf-8")
    return run, raw, frames


def _hud(sim: Path):
    return [json.loads(line) for line in (sim / "hud_lanes.jsonl").read_text().splitlines()]


# results 0..7 and 18..22 have the ego lanes, 8..17 (t = 800 .. 1700 ms) have none
VL_PRESENT = [True] * 8 + [False] * 10 + [True] * 5


def test_vl_variant_draws_the_virtual_lines_on_the_fallback_frames_only(tmp_path):
    run, raw, frames = _vl_run(tmp_path, VL_PRESENT)
    s = lr.simulate(raw, run, "VL", tmp_path / "vl", window_min=(0.0, 0.05))
    assert s["variant"] == "VL" and s["vl_onsets"] == 1
    hud = _hud(tmp_path / "vl")
    assert [h["video_ms"] for h in hud] == frames
    virtual = [h for h in hud if h["virtual"]]
    # no ego pair from t = 800: loss > 300 ms first at the 1150 ms frame; back from t = 1800, fade 2000 .. 2300 (alpha 1 -> 0)
    assert [h["video_ms"] for h in virtual] == list(range(1150, 2251, 50)) and s["vl_frames_virtual"] == 23
    assert all(not h["virtual"] and "alpha" not in h for h in hud if h["video_ms"] < 1150 or h["video_ms"] > 2250)
    first = next(h for h in virtual if h["video_ms"] == 1150)
    left, right = g3.parse_lanes(first["lanes"])
    assert first["alpha"] == 1.0 and first["vp"] == pytest.approx([VP_VX, VP_VY], abs=1e-3) and first["horizon_y"] == pytest.approx(VP_VY, abs=1e-3)
    # car-width corridor: half width 0.9 * (720 - 240) / 1.5 = 288 px at the bottom row, x = 500 -+ 288, straight up to the VP
    assert left[0, 1] == pytest.approx(720.0) and left[0, 0] == pytest.approx(212.0, abs=0.1) and right[0, 0] == pytest.approx(788.0, abs=0.1)
    assert left[-1, 1] == pytest.approx(VP_VY + 0.08 * H, abs=0.1)                  # the lines end 8 % of the height below the horizon
    assert float(left[:, 0].max()) < VP_VX < float(right[:, 0].min())
    assert {h["video_ms"]: h["alpha"] for h in virtual}[2000] == 1.0
    assert {h["video_ms"]: h["alpha"] for h in virtual}[2050] == pytest.approx(1 - 50 / 300, abs=1e-3)
    assert not hud[0]["virtual"] and not hud[-1]["virtual"]               # the first frames and the last one (2300: fade over) are real


def test_vl_is_vp_for_the_decisions_and_the_metrics_and_writes_the_vl_block(tmp_path):
    run, raw, _ = _vl_run(tmp_path, VL_PRESENT)
    lr.simulate(raw, run, "VP", tmp_path / "vp", window_min=(0.0, 0.05))
    lr.simulate(raw, run, "VL", tmp_path / "vl", window_min=(0.0, 0.05))
    a = json.loads((tmp_path / "vp" / "offline_run.json").read_text())["items"]
    b = json.loads((tmp_path / "vl" / "offline_run.json").read_text())["items"]
    assert a == b
    mp = json.loads((tmp_path / "vp" / "metrics.json").read_text())
    mv = json.loads((tmp_path / "vl" / "metrics.json").read_text())
    for k in ("J1", "J2", "J3", "J3_decision", "O_over", "far_len", "vp"):
        assert mv[k] == mp[k], k
    vl = mv["vl"]
    assert vl["frames"] == len(_hud(tmp_path / "vl")) and vl["frames_virtual"] == 23 and vl["onsets"] == 1
    assert vl["share_virtual"] == pytest.approx(23 / vl["frames"])
    assert vl["results"] == len(VL_PRESENT) and vl["results_ego_plausible"] == 13 and vl["calibration"] == "geometry"
    assert (vl["params"]["lost_ms"], vl["params"]["back_ms"], vl["params"]["fade_ms"]) == (300, 200, 300)
    assert mv["params"]["variant"] == "VL" and mv["params"]["virtual_fallback"] is True and mv["params"]["vl_cal"] == "geometry"
    assert "vl" not in mp and mp["params"]["virtual_fallback"] is False
    # the other variants keep the two-key hud record
    assert all(set(h) == {"video_ms", "lanes"} for h in _hud(tmp_path / "vp"))


def test_vl_without_any_loss_never_draws_the_corridor(tmp_path):
    run, raw, _ = _vl_run(tmp_path, [True] * 12, name="steady")
    s = lr.simulate(raw, run, "VL", tmp_path / "o", window_min=(0.0, 0.03))
    assert s["vl_frames_virtual"] == 0 and s["vl_onsets"] == 0
    assert all(not h["virtual"] for h in _hud(tmp_path / "o"))
    # before the first lane result nothing is evaluated: no corridor at the first frames either
    run2, raw2, _ = _vl_run(tmp_path, [False] * 12, name="blank")
    s2 = lr.simulate(raw2, run2, "VL", tmp_path / "o2", window_min=(0.0, 0.03))
    assert s2["vl_frames_virtual"] > 0                          # no ego pair at all: the corridor comes after > 300 ms
    first = next(h for h in _hud(tmp_path / "o2") if h["virtual"])
    assert first["video_ms"] == 350                             # result 0 at t = 0 has no ego pair: lost from 0, shown at the first frame > 300 ms
    assert first["vp"] == pytest.approx([W / 2.0, 0.45 * H])    # no VP accepted: the fallback horizon


def test_vl_cal_fixes_the_vp_and_draws_the_calibrated_corridor(tmp_path):
    run, raw, _ = _vl_run(tmp_path, VL_PRESENT)
    s = lr.simulate(raw, run, "VL", tmp_path / "cal", window_min=(0.0, 0.05), vl_cal=lr.parse_vl_cal(json.dumps(VL_CAL)))
    assert s["vl_onsets"] == 1
    m = json.loads((tmp_path / "cal" / "metrics.json").read_text())
    assert m["vp"]["established_at_result"] == 0                # the calibrated VP makes the estimate established from the first result
    assert m["vl"]["calibration"]["x_left"] == 300.0 and m["params"]["vl_cal"]["x_right"] == 700.0
    first = next(h for h in _hud(tmp_path / "cal") if h["virtual"])
    left, right = g3.parse_lanes(first["lanes"])
    assert left[0, 0] == pytest.approx(300.0, abs=0.1) and right[0, 0] == pytest.approx(700.0, abs=0.1) and left[0, 1] == pytest.approx(720.0)
    assert first["vp"] == pytest.approx([500.0, 240.0])
    # a calibration made on another image size is scaled to the image of the run (here half the size: x * 2, y * 2)
    half = {**VL_CAL, "vp_x": 250.0, "vp_y": 120.0, "x_left": 150.0, "x_right": 350.0, "image_w": 500, "image_h": 360}
    lr.simulate(raw, run, "VL", tmp_path / "cal2", window_min=(0.0, 0.05), vl_cal=lr.parse_vl_cal(json.dumps(half)))
    first2 = next(h for h in _hud(tmp_path / "cal2") if h["virtual"])
    l2, r2 = g3.parse_lanes(first2["lanes"])
    assert l2[0, 0] == pytest.approx(300.0, abs=0.1) and r2[0, 0] == pytest.approx(700.0, abs=0.1) and first2["vp"] == pytest.approx([500.0, 240.0])


def test_vl_cal_is_refused_by_the_other_variants_and_the_cli_takes_it(tmp_path, capsys):
    run, raw, _ = _vl_run(tmp_path, VL_PRESENT)
    with pytest.raises(SystemExit):
        lr.simulate(raw, run, "v2", tmp_path / "bad", vl_cal=lr.parse_vl_cal(json.dumps(VL_CAL)))
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "VL", "--vl-cal", json.dumps(VL_CAL),
                    "--out", str(tmp_path / "o"), "--j3-from-min", "0", "--j3-to-min", "0.05"]) == 0
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1 and json.loads(line[0])["variant"] == "VL" and json.loads(line[0])["vl_onsets"] == 1
    assert lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "VL", "--vp-params", "60,6,0.9,2.6",
                    "--out", str(tmp_path / "o2"), "--j3-from-min", "0", "--j3-to-min", "0.05"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "v2", "--vl-cal", json.dumps(VL_CAL), "--out", str(tmp_path / "o3")])
    with pytest.raises(SystemExit):
        lr.main(["simulate", "--raw", str(raw), "--run", str(run), "--variant", "VL", "--vl-cal", "{}", "--out", str(tmp_path / "o4")])
