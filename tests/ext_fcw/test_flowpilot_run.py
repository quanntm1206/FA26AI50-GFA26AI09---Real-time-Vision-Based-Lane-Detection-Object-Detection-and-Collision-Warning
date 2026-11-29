import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ext_fcw import flowpilot_run as fp  # noqa: E402
from scripts.oprun import op_offline as o  # noqa: E402


def raw_with(b3=-10.0, b5=-10.0, lead_x=30.0, lead_sel=0.0):
    """Synthetic [6609] output: meta logits for the first interval, lead group 2 selected for slot 0."""
    out = np.zeros(fp.OUTPUT_SIZE + fp.TEMPORAL_SIZE, np.float32)
    m = fp.DESIRE_STATE_IDX + fp.DESIRE_LEN
    for i in range(5):
        out[m + 4 + i * 6] = b3
        out[m + 6 + i * 6] = b5
    g = 2
    out[fp.LEAD_IDX + g * 51: fp.LEAD_IDX + g * 51 + 4] = [lead_x, 1.0, 5.0, -0.5]
    out[fp.LEAD_IDX + g * 51 + 48] = 3.0                                   # selection logit of slot 0 for mixture 2
    out[fp.LEAD_PROB_IDX] = 2.0
    out[fp.OUTPUT_SIZE:] = 0.25
    return out


def logit(p):
    return float(np.log(p / (1 - p)))


def test_offsets_match_driving_f2_output_size():
    assert fp.LEAD_IDX == 5755 and fp.LEAD_PROB_IDX == 6010 and fp.DESIRE_STATE_IDX == 6013 and fp.POSE_IDX == 6085
    assert fp.OUTPUT_SIZE == 6097 and fp.OUTPUT_SIZE + fp.TEMPORAL_SIZE == 6609


def test_parse_outputs_lead_and_brake_probs():
    p = fp.parse_outputs(raw_with(b3=logit(0.8), b5=logit(0.2), lead_x=42.0))
    assert p["lead"][0, 0, 0] == pytest.approx(42.0) and p["lead"][0, 0, 2] == pytest.approx(5.0)
    assert p["lead_prob"][0] == pytest.approx(1 / (1 + np.exp(-2.0)), abs=1e-6)
    assert p["brake3"][0] == pytest.approx(0.8, abs=1e-5) and p["brake5"][0] == pytest.approx(0.2, abs=1e-5)
    assert p["state"].shape == (512,) and float(p["state"][0]) == 0.25
    with pytest.raises(ValueError):
        fp.parse_outputs(np.zeros(100))


def test_hard_brake_needs_full_buffers():
    hb = fp.HardBrakeF2()
    seq = [hb.update(0.5, 0.9) for _ in range(6)]
    assert seq == [False, False, False, False, True, True]               # 5-slot buffer fills after the 5th frame


def test_hard_brake_threshold_edges():
    def run(vals5, vals3):
        h = fp.HardBrakeF2()
        r = False
        for a, b in zip(vals5, vals3):
            r = h.update(a, b)
        return r
    assert run([0.051, 0.051, 0.151, 0.151, 0.151], [0.71] * 5)
    assert not run([0.05, 0.051, 0.151, 0.151, 0.151], [0.71] * 5)        # slot 0 needs > 0.05
    assert not run([0.051, 0.051, 0.15, 0.151, 0.151], [0.71] * 5)        # slot 2 needs > 0.15
    assert not run([0.5] * 5, [0.7] * 5)                                  # brake3 needs > 0.7 on the last three slots
    assert run([0.5] * 5, [0.1, 0.1, 0.71, 0.71, 0.71])                   # older brake3 slots are not in the 3-slot buffer
    assert not run([0.5] * 5, [0.71, 0.71, 0.1, 0.71, 0.71])


def test_onsets_rising_edge():
    t = np.arange(8) * 0.05
    f = np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)
    assert o.onsets_from(t, f) == pytest.approx([0.05, 0.25, 0.35])


def test_csv_row_columns():
    p = fp.parse_outputs(raw_with())
    p["hard_brake_predicted"] = True
    row = fp.csv_row(1.0, 1.01, p)
    assert len(row) == len(fp.CSV_COLS) and row[-1] == 1 and row[2] == pytest.approx(30.0)


def test_warp_matrix_is_the_op_one_with_flowpilot_conventions():
    # flowpilot Preprocess.eulerAnglesToRotationMatrix (transposed) == euler2rot used by op_offline
    r, p, y = 0.01, 0.03, -0.02
    cp, sp, sr, cr, sy, cy = np.cos(p), np.sin(p), np.sin(r), np.cos(r), np.sin(y), np.cos(y)
    rot = np.array([[cp * cy, cp * sy, -sp], [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp], [cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp]])
    assert np.allclose(rot.T, o.euler2rot([r, p, y]), atol=1e-12)
