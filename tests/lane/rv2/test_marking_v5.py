"""Ported from dl_marking_v5_20261003/test_marking_v5.py (H1, Lane RV3). Focused tests for marking v5. Run: python -m pytest -q test_marking_v5.py"""
import json
from argparse import Namespace

import numpy as np
import pytest

from adas_baselines.lane.rv2 import marking_v5 as V

XS, OFFS = V.XS, V.OFFS
C2P = {"k": 3, "t_min": 6, "rho": 0.5, "double_frac": 0.2, "o_solid": 0.6, "g_solid": 1.0, "g_broken": 0.8}
C0P = {"d_paint": 15, "o_solid": 0.6, "g_solid": 1.0, "g_broken": 0.8}
RNG = np.random.default_rng(0)


def _strip(bg=140.0, noise=3.0):
    return (bg + RNG.normal(0, noise, (len(XS), len(OFFS)))).astype(np.float32)


def _paint(g, off, value, rows=None, width=0.12):
    for i, x in enumerate(XS):
        if rows is None or rows(x):
            g[i, np.abs(OFFS - off) <= width / 2 + 1e-9] = value


def _curb(g, start=0.30, value=170.0):
    g[:, OFFS >= start] = value                          # bright step that continues to the strip edge (curb/sidewalk)


def test_curb_step_is_not_a_second_stripe():
    g = _strip(); _paint(g, 0.0, 235.0); _curb(g)
    y = np.zeros_like(g, bool)
    d = V.frame_decision_c2(g, y, "ok", 25.0, C2P)
    assert d["type"] == "solid" and d["multiplicity"] == "single"


def test_weak_bump_is_not_a_second_stripe():
    g = _strip(); _paint(g, 0.0, 235.0); _paint(g, 0.33, 165.0, width=0.06)   # +25 bump vs +95 paint (Town15 pattern)
    d = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["multiplicity"] == "single"


def test_round4_c0_reads_weak_bump_as_double():  # documents the measured failure the fix targets
    g = _strip(); _paint(g, 0.0, 235.0); _paint(g, 0.33, 165.0, width=0.06)
    d = V.frame_decision("C0", g, np.zeros_like(g, bool), "ok", 25.0, C0P)
    assert d["multiplicity"] == "double"


def test_true_double_solid():
    g = _strip(); _paint(g, -0.12, 230.0); _paint(g, 0.12, 228.0)
    d = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "solid" and d["multiplicity"] == "double"


def test_mixed_double():
    g = _strip(); _paint(g, -0.12, 230.0); _paint(g, 0.12, 228.0, rows=lambda x: (x % 4.6) < 3.0)
    d = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "mixed" and d["multiplicity"] == "double"


def test_low_contrast_uniform_road_still_solid():
    g = _strip(bg=214.0, noise=1.0); _paint(g, 0.0, 226.0)          # +12 worn paint on a bright uniform road (Town07 pattern)
    d = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "solid"
    assert V.frame_decision("C0", g, np.zeros_like(g, bool), "ok", 25.0, C0P)["type"] != "solid"   # absolute 15 misses it


def test_broken_single():
    g = _strip(); _paint(g, 0.0, 230.0, rows=lambda x: (x % 9.0) < 3.0)
    d = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "broken" and d["multiplicity"] == "single"


def test_rows_beyond_observed_range_are_not_gaps():
    g = _strip(); _paint(g, 0.0, 230.0, rows=lambda x: x <= 15.0)    # polyline leaves the stripe beyond 15 m
    y = np.zeros_like(g, bool)
    assert V.frame_decision("C1", g, y, "ok", 15.0, C0P)["type"] == "solid"
    assert V.frame_decision_c2(g, y, "ok", 15.0, C2P)["type"] == "solid"
    assert V.frame_decision("C0", g, y, "ok", 15.0, C0P)["type"] != "solid"


def test_short_evidence_and_identity_lost_fail_closed():
    g = _strip(); y = np.zeros_like(g, bool)
    assert V.frame_decision_c2(g, y, "ok", 12.0, C2P)["type"] is None          # only 5..12 m observed -> < 10 m evidence
    assert V.frame_decision_c2(g, y, "IDENTITY_LOST", 25.0, C2P)["type"] is None


def test_yellow_colour_from_main_stripe():
    g = _strip(); _paint(g, 0.0, 230.0)
    y = np.zeros_like(g, bool); y[:, np.abs(OFFS) <= 0.06] = True
    assert V.frame_decision_c2(g, y, "ok", 25.0, C2P)["color"] == "yellow"


def test_fit_refuses_unseen_maps(tmp_path):
    s = tmp_path / "s.npz"
    np.savez(s, keys=np.array(["e#0"]), gray=np.zeros((1, len(XS), len(OFFS)), np.float32), yellow=np.zeros((1, len(XS), len(OFFS)), bool),
             status=np.array(["ok"]), xobs=np.zeros((1, 2), np.float32))
    gt = tmp_path / "g.json"
    gt.write_text(json.dumps({"map": "Town12", "episodes": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        V.cmd_fit(Namespace(pairs=[f"x={s}={gt}"], out=str(tmp_path / "o.json"), workers=1))


OFFS_W = np.round(np.arange(-0.75, 0.75 + 1e-9, 0.03), 3)


def _wide(bg=140.0, noise=3.0):
    return (bg + RNG.normal(0, noise, (len(XS), len(OFFS_W)))).astype(np.float32)


def _paint_w(g, off_of_x, value, width=0.12):
    for i, x in enumerate(XS):
        g[i, np.abs(OFFS_W - off_of_x(x)) <= width / 2 + 1e-9] = value


def test_c3_reads_central_window_of_wide_strip():
    g = _wide(); _paint_w(g, lambda x: -0.12, 230.0); _paint_w(g, lambda x: 0.12, 228.0)
    _paint_w(g, lambda x: 0.65, 240.0)                                # bright line outside +-0.45 m must be ignored
    d = V.frame_decision("C3", g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "solid" and d["multiplicity"] == "double"


def test_c4_tracks_double_line_drifting_out_of_central_band():
    drift = lambda x: 0.03 * (x - 5.0)                                # +0.6 m at 25 m (curve the polyline does not follow)
    g = _wide(); _paint_w(g, lambda x: drift(x) - 0.12, 230.0); _paint_w(g, lambda x: drift(x) + 0.12, 228.0)
    y = np.zeros_like(g, bool)
    assert V.frame_decision("C4", g, y, "ok", 25.0, C2P)["multiplicity"] == "double"
    assert V.frame_decision("C4", g, y, "ok", 25.0, C2P)["type"] == "solid"
    assert V.frame_decision("C3", g, y, "ok", 25.0, C2P)["type"] != "solid" or \
        V.frame_decision("C3", g, y, "ok", 25.0, C2P)["multiplicity"] != "double"


def test_c4_drift_is_bounded():
    g = _wide(); _paint_w(g, lambda x: 0.0, 230.0); _curb_w = OFFS_W >= 0.55
    g[:, _curb_w] = 175.0                                             # curb step at the strip edge never captures the window
    d = V.frame_decision("C4", g, np.zeros_like(g, bool), "ok", 25.0, C2P)
    assert d["type"] == "solid" and d["multiplicity"] == "single"


def test_c6_normalise_masks_rows_beyond_observed_range():
    from adas_baselines.lane.rv2 import marking_cnn_v5 as C
    g = _wide(); g[0, 0] = np.nan
    x = C.normalise(g, 15.0)
    assert x.shape == (2, len(XS), len(OFFS_W))
    assert x[1, XS > 15.0].sum() == 0 and x[0, XS > 15.0].sum() == 0
    assert x[1, 0, 0] == 0 and x[1, 1, 0] == 1


def test_c7_multiplicity_gate_restricts_classes():
    from adas_baselines.lane.rv2 import marking_cnn_v5 as C
    frames = [("t", "e#0", np.zeros((2, 1, 1), np.float32), None, None)]
    p = np.array([0.1, 0.0, 0.2, 0.0, 0.7])                                # CNN alone: mixed/double
    k = "t::e#0"
    assert C.frame_decisions(frames, {k: p}, 0.5, {})[k]["type"] == "mixed"
    d = C.frame_decisions(frames, {k: p}, 0.5, {}, {k: "single"})[k]     # C4 says single -> broken/single (0.2/0.3)
    assert d["type"] == "broken" and d["multiplicity"] == "single"
    d = C.frame_decisions(frames, {k: np.array([0.3, 0.0, 0.3, 0.0, 0.4])}, 0.6, {}, {k: "single"})[k]
    assert d["type"] is None and d["reason"] == "LOW_CONFIDENCE"         # renormalised 0.5 < tau fails closed


def test_c6_model_hash_mismatch_refused(tmp_path):
    import torch
    from adas_baselines.lane.rv2 import marking_cnn_v5 as C
    m = tmp_path / "m.pt"; torch.save(C.Net().state_dict(), m)
    with pytest.raises(ValueError):
        C.run_c6([], {"model": str(m), "model_sha256": "0" * 64, "tau": 0.5, "c4": C2P})
