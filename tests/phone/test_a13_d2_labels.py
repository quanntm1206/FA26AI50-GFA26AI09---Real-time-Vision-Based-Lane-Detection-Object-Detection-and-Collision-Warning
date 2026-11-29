"""amendment_13 D2: pseudo-label ignore rules (a73_pseudo_labels.py v2) and the masked training loss (finetune_student_a73.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lane"))
sys.path.insert(0, str(ROOT / "src"))
import a73_pseudo_labels as pl  # noqa: E402


def lane(x_bottom: float, y_top: float = 300.0, y_bot: float = 590.0, slope: float = 0.5) -> np.ndarray:
    ys = np.linspace(y_bot, y_top, 20)
    return np.c_[x_bottom + slope * (y_bot - ys), ys].astype(np.float32)


def test_v2_slots_equal_v1_assignment():
    hi = [lane(600), lane(1000), lane(300)]
    slots, ign, below, n = pl.ignore_rules(hi, [], 20.0, 10.0, 560.0)
    v1 = pl.assign_slots(hi)
    assert all((a is None and b is None) or np.array_equal(a, b) for a, b in zip(slots, v1))
    assert ign == [False] * 4 and below == [None] * 4 and n == {"R1": 0, "R2": 0, "R3": 0}


def test_r1_uncertain_lane_in_empty_slot_is_ignored():
    hi = [lane(600)]                      # ego-left only
    unc = [lane(1000)]                    # an uncertain ego-right
    slots, ign, _, n = pl.ignore_rules(hi, unc, 20.0, 10.0, 560.0)
    assert slots[2] is None and ign[2] and not ign[1] and n["R1"] == 1


def test_r1_does_not_ignore_a_slot_holding_a_confident_lane():
    hi = [lane(600), lane(1000)]
    unc = [lane(700)]                     # would push the 600 lane outward in the mixed assignment
    slots, ign, _, _ = pl.ignore_rules(hi, unc, 20.0, 10.0, 560.0)
    assert slots[1] is not None and not ign[1]


def test_r2_empty_ego_slot_only_when_slow():
    _, ign_slow, _, n = pl.ignore_rules([lane(600)], [], 3.0, 10.0, 560.0)
    assert ign_slow[2] and not ign_slow[1] and n["R2"] == 1
    _, ign_fast, _, _ = pl.ignore_rules([lane(600)], [], 15.0, 10.0, 560.0)
    assert ign_fast == [False] * 4
    _, ign_nogps, _, _ = pl.ignore_rules([lane(600)], [], None, 10.0, 560.0)
    assert ign_nogps == [False] * 4


def test_r3_short_ego_lane_marks_rows_below():
    _, _, below, n = pl.ignore_rules([lane(600, y_bot=500)], [], 20.0, 10.0, 560.0)
    assert below[1] == pytest.approx(500.0) and n["R3"] == 1


def test_speed_at_nearest():
    sp = (np.array([0, 1000, 2000]), np.array([1.0, 2.0, 3.0]))
    assert pl.speed_at(sp, 1400) == 2.0 and pl.speed_at(sp, 1600) == 3.0 and pl.speed_at(sp, -50) == 1.0
    assert pl.speed_at(None, 5) is None


torch = pytest.importorskip("torch")


def test_apply_ignore_and_masked_loss():
    import finetune_student_a73 as ft
    loc = np.full((4, ft.N_ROWS), -1, dtype=np.int64)
    loc[1, :10] = 5
    ft.apply_ignore(loc, [False, False, True, False], [None, float(ft.ROWS[9]), None, None])
    assert (loc[2] == -2).all()
    assert (loc[1, :10] == 5).all() and (loc[1, 10:] == -1).all()   # rows above the lane end (smaller y) stay absent

    class M(torch.nn.Module):
        def split(self, out):
            return out[..., :8], out[..., 8:]
    m = M()
    out = torch.randn(1, 4, ft.N_ROWS, 10)
    full = torch.from_numpy(np.where(loc == -2, -1, loc))[None]
    tx = torch.full((1, 4, ft.N_ROWS), -1.0)
    # no -2 cell: identical to the D1 loss
    a, _ = ft.masked_loss(out, full, tx, m, 0.0)
    b, _ = ft.loss_fn(out, full, tx, m, 0.0)
    assert torch.allclose(a, b)
    # ignored cells: changing their logits does not change the loss
    masked = torch.from_numpy(loc)[None]
    l1, _ = ft.masked_loss(out, masked, tx, m, 0.0)
    out2 = out.clone()
    out2[0, 2] += 5.0
    l2, _ = ft.masked_loss(out2, masked, tx, m, 0.0)
    assert torch.allclose(l1, l2)


# ---------------------------------------------------------------- amendment_13 D1H merge (scripts/phone/lane_hybrid_merge.py)
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import lane_hybrid_merge as hm  # noqa: E402

W, H, CTF = 1920, 1080, 0.17


def bmp_lane(x_bottom: float, y0: float, y1: float, slope: float = 0.3, step: float = 5.27) -> np.ndarray:
    top, ch = hm.app_crop(W, H, CTF)
    ys = np.arange(top + ch, top + y0 * ch / 590.0 - 1e-6, -step)
    ys = ys[ys >= top + y0 * ch / 590.0]
    ys = ys[ys <= top + y1 * ch / 590.0]
    return np.c_[x_bottom + slope * (top + ch - ys), ys]


def test_merge_takes_near_rows_from_student_and_far_rows_from_d1():
    near = [bmp_lane(700, 380, 590)]            # student: short (no far rows)
    far = [bmp_lane(705, 280, 520)]             # D1: long but loses the nearest rows
    out = hm.merge_lanes(near, far, W, H, CTF)
    assert len(out) == 1
    top, ch = hm.app_crop(W, H, CTF)
    ys = out[0][:, 1]
    assert ys.max() == pytest.approx(near[0][:, 1].max())     # nearest row kept from the student
    assert ys.min() == pytest.approx(far[0][:, 1].min())      # farthest row from D1
    split = top + 430 * ch / 590
    for x, y in out[0]:
        src = near[0] if y >= split - 0.25 and np.any(np.isclose(near[0][:, 1], y)) else far[0]
        assert np.any(np.isclose(src[:, 0], x) & np.isclose(src[:, 1], y))


def test_merge_kink_uses_student_whole_and_keeps_unpaired():
    near = [bmp_lane(700, 300, 590, slope=0.3)]
    far = [bmp_lane(720, 300, 590, slope=0.6), bmp_lane(1500, 300, 590)]   # paired lane bends away; second lane unpaired
    out = hm.merge_lanes(near, far, W, H, CTF)
    assert any(np.array_equal(o, near[0]) for o in out)
    assert any(np.array_equal(o, far[1]) for o in out)
    assert len(out) == 2
