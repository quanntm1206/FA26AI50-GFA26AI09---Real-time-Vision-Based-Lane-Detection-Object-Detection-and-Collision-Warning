import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.oprun import op_offline as o  # noqa: E402


def proj(m, u, v):
    p = m @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def test_vp_maps_to_camera_vanishing_point_a73():
    # the model-frame vanishing point (256, 47.6) must land on the calibrated A73 (cx, v0), for img and big_img
    e = o.euler_from_vp(1044.4, 479.1, o.A73_K)
    assert e[0] == 0 and e[2] > 0 and e[1] > 0                      # VP right of / above the principal point (960, 540)
    assert np.allclose(proj(o.get_warp_matrix(e, o.A73_K, False), 256.0, 47.6), (1044.4, 479.1), atol=1e-6)
    assert np.allclose(proj(o.get_warp_matrix(e, o.A73_K, True), 256.0, 0.5 * (256 + 47.6)), (1044.4, 479.1), atol=1e-6)


def test_euler_from_vp_hand_values():
    e = o.euler_from_vp(960 + 1278.3, 540 - 1278.3, o.A73_K)       # xn = 1, yn = -1
    assert abs(e[2] - np.pi / 4) < 1e-12
    assert abs(e[1] - np.arctan(np.cos(np.pi / 4))) < 1e-12


def test_warp_known_point_zero_calibration():
    m = o.get_warp_matrix(np.zeros(3), o.NEO_K, False)
    assert np.allclose(proj(m, 356.0, 97.6), (582.0 + 100, 437.0 + 50), atol=1e-6)    # offset from the VP is kept at equal focal length (910)
    mb = o.get_warp_matrix(np.zeros(3), o.NEO_K, True)                                  # sbigmodel fl 455: half the offset of the same ray
    assert np.allclose(proj(mb, 256.0 + 50, 0.5 * (256 + 47.6) + 25), (582.0 + 100, 437.0 + 50), atol=1e-6)


def test_warp_image_moves_dot_to_expected_model_pixel():
    import cv2
    frame = np.zeros((874, 1164, 3), np.uint8)
    cv2.circle(frame, (682, 487), 3, (255, 255, 255), -1)           # (582 + 100, 437 + 50)
    out = o.warp_to_model(frame, o.get_warp_matrix(np.zeros(3), o.NEO_K, False))
    assert out.shape == (256, 512, 3)
    ys, xs = np.nonzero(out[..., 0] > 100)
    assert abs(xs.mean() - 356.0) < 1.0 and abs(ys.mean() - 97.6) < 1.0


def test_pack_yuv420_shape_and_plane_order():
    bgr = np.zeros((256, 512, 3), np.uint8)
    vals = {(0, 0): 40, (1, 0): 100, (0, 1): 160, (1, 1): 220}      # (row parity, col parity)
    for (r, c), v in vals.items():
        bgr[r::2, c::2] = v
    p = o.pack_yuv420_6ch(bgr)
    assert p.shape == (6, 128, 256) and p.dtype == np.uint8
    ys = [int(p[i].mean()) for i in range(4)]
    assert ys == sorted(ys)                                         # ch0..3 follow (0,0), (1,0), (0,1), (1,1) with increasing luma
    assert p[0].std() == 0 and p[3].std() == 0
    assert np.all(np.abs(p[4].astype(int) - 128) <= 1) and np.all(np.abs(p[5].astype(int) - 128) <= 1)   # gray -> U = V = 128


def test_pack_chroma_order_u_before_v():
    bgr = np.zeros((256, 512, 3), np.uint8)
    bgr[..., 2] = 255                                               # pure red: U < 128 < V
    p = o.pack_yuv420_6ch(bgr)
    assert p[4].mean() < 128 < p[5].mean()


def meta_with(hb3=0.0, hb5=0.0):
    m = np.zeros((1, 55), np.float32)
    m[0, o.HARD_BRAKE_3][0] = hb3
    m[0, o.HARD_BRAKE_5][0] = hb5
    return m


def test_hard_brake_buffer_rising_edge():
    hb = o.HardBrake()
    seq = [(0.8, 0.2)] * 4 + [(0.8, 0.2)] + [(0.5, 0.2)] + [(0.8, 0.2)] * 3
    out = [hb.update(meta_with(*s)) for s in seq]
    # 5-slot buffer: True first at the 5th sample; hb3 drops to 0.5 at sample 6 -> False; needs 2 consecutive hb3 > 0.7 again -> True at sample 8
    assert out == [False, False, False, False, True, False, False, True, True]
    t = np.arange(len(out)) * 0.05
    assert o.onsets_from(t, np.array(out)) == pytest.approx([4 * 0.05, 7 * 0.05])


def test_hard_brake_per_slot_thresholds():
    hb = o.HardBrake()
    low = [hb.update(meta_with(0.9, 0.06)) for _ in range(5)]       # 0.06 > 0.05 but <= 0.15 on the three newest slots
    assert not any(low)
    hb = o.HardBrake()
    seq = [0.06, 0.06, 0.2, 0.2, 0.2]                                # old two slots only need > 0.05
    assert [hb.update(meta_with(0.9, x)) for x in seq][-1] is True
    hb = o.HardBrake()
    assert [hb.update(meta_with(0.9, x)) for x in [0.04, 0.06, 0.2, 0.2, 0.2]][-1] is False   # oldest slot 0.04 <= 0.05


def test_onsets_from_edges_only():
    t = np.arange(8) * 0.05
    assert o.onsets_from(t, np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)) == pytest.approx([0.05, 0.25, 0.35])
    assert o.onsets_from(t, np.ones(8, bool)) == [0.0]
    assert o.onsets_from(t, np.zeros(8, bool)) == []


def test_iter_grid_nearest_and_lazy_getter():
    calls = []
    times = [i / 30.0 for i in range(31)]                           # 30 fps, 1 s

    def frames():
        for i, t in enumerate(times):
            yield t, (lambda i=i: (calls.append(i), i)[1])
    got = list(o.iter_grid(frames(), 0.05))
    assert [round(g[0], 3) for g in got[:5]] == [0.0, 0.05, 0.1, 0.15, 0.2]
    # grid 0.05 -> frames at 0, 1.5, 3, 4.5 ... of the 1/30 s index: frame 1 or 2 for 0.05 (both 16.7 ms away, float tie), 3 for 0.1
    assert got[0][2] == 0 and got[1][2] in (1, 2) and got[2][2] == 3
    assert all(abs(g[1] - g[0]) <= 1 / 60 + 1e-9 for g in got)
    assert len(calls) < len(times)                                  # frames that are never the best of their bin are never retrieved... or retrieved at most once
    assert len(set(calls)) == len(calls)


def test_parse_outputs_slices_and_values():
    raw = np.zeros((1, 2576), np.float32)
    raw[0, o.HARD_BRAKE_5.start + 0] = 0.0                           # sigmoid(0) = 0.5
    raw[0, 917:1061] = 0.0
    raw[0, 917:917 + 4] = [31.0, 1.0, -2.0, 0.5]                     # lead 0, t = 0: x y v a (first 4 values of the mu block)
    raw[0, 1061] = 20.0
    p = o.parse_outputs(raw)
    assert p["meta"].shape == (1, 55) and abs(p["meta"][0, 3] - 0.5) < 1e-6
    assert p["lead"].shape == (1, 3, 6, 4) and np.allclose(p["lead"][0, 0, 0], [31.0, 1.0, -2.0, 0.5])
    assert p["lead_prob"].shape == (1, 3) and p["lead_prob"][0, 0] > 0.999 and abs(p["lead_prob"][0, 1] - 0.5) < 1e-6
    assert p["lead_std"].shape == (1, 3, 6, 4) and np.allclose(p["lead_std"], 1.0)           # exp(0)


def test_euler_from_extrinsic_logged_matrix_and_unset():
    ext = [-0.007729, 0.999970, -0.000045, 0.000054, 0.044445, 0.000388, 0.999012, -1.198814, -0.998982, -0.007719, 0.044447, -0.053336]
    e = np.degrees(o.euler_from_extrinsic(ext))
    assert abs(e[0]) == 0 and abs(e[1] - 2.546) < 0.01 and abs(e[2] - 0.443) < 0.01
    assert np.all(o.euler_from_extrinsic([0.0] * 12) == 0)
    # forward axis = column 0 (sign-free): the same result for the sign-flipped matrix
    assert np.allclose(o.euler_from_extrinsic([-v for v in ext]), o.euler_from_extrinsic(ext))
    # VP of the calibration lands on the matrix forward axis in the camera
    m = o.get_warp_matrix(o.euler_from_extrinsic(ext), o.NEO_K, False)
    u, v = proj(m, 256.0, 47.6)
    assert abs(u - (582 + 910 * 0.007729 / 0.998982)) < 0.5 and abs(v - (437 - 910 * 0.044445 / 0.998982)) < 0.5


def test_rot_roundtrip():
    e = np.array([0.02, -0.04, 0.07])
    assert np.allclose(o.rot2euler(o.euler2rot(e)), e)


@pytest.mark.skipif(not o.ONNX_PATH.is_file(), reason="openpilot onnx not present")
def test_model_state_shift_and_shapes():
    m = o.OpModel(providers=["CPUExecutionProvider"])
    assert set(m.state_pairs) == {"state_img_q", "state_desire_q", "state_feat_q"}
    img = np.full((6, 128, 256), 7, np.uint8)
    p = m.step(img, img)
    assert p["lead"].shape == (1, 3, 6, 4) and p["meta"].shape == (1, 55) and p["hard_brake_predicted"] in (True, False)
    assert np.all(m.state["state_img_q"][:, -1] == 7) and np.all(m.state["state_img_q"][:, :-1] == 0)
    img2 = np.full((6, 128, 256), 9, np.uint8)
    m.step(img2, img2)
    assert np.all(m.state["state_img_q"][:, -1] == 9) and np.all(m.state["state_img_q"][:, -2] == 7)
    assert np.allclose(m.traffic, [[1, 0]]) and np.allclose(m.action_t, [[0.275, 0.375]])


def test_csv_row_and_write_run(tmp_path):
    p = {"lead": np.zeros((1, 3, 6, 4), np.float32), "lead_prob": np.full((1, 3), 0.9, np.float32), "meta": np.zeros((1, 55), np.float32),
         "hard_brake_predicted": True}
    p["lead"][0, 0, 0] = [25.0, -0.5, 3.0, 0.1]
    row = o.csv_row(1.0, 1.01, p)
    assert len(row) == len(o.CSV_COLS) and row[2] == 25.0 and row[-1] == 1
    rows = [o.csv_row(i * 0.05, i * 0.05, {**p, "hard_brake_predicted": i in (2, 3, 6)}) for i in range(8)]
    ons = o.write_run(tmp_path / "r.csv", rows)
    assert ons == pytest.approx([0.1, 0.3])
    assert (tmp_path / "r_onsets.csv").read_text().split() == ["onset_t_s", "0.1", "0.3"]
