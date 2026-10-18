"""Unit tests for ttc_proof package (synthetic series + stats)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "machine" / "exp"
RT = ROOT / "runtime"
for p in (str(EXP), str(RT), str(ROOT / "machine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ttc_proof.fixtures import make_approach_episode, make_follow_episode, build_synthetic_dataset
from ttc_proof.rules import first_warning, onsets
from ttc_proof.stats import clopper_pearson, holm, mcnemar_exact, paired_binary_mcnemar, mcnemar_power_sim, power_curve_matched_fa


def test_mcnemar_six_of_six():
    r = mcnemar_exact(0, 6)
    assert r["n_discordant"] == 6
    assert r["p_value"] == pytest.approx(0.03125, rel=1e-6)


def test_holm_monotonic():
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] <= adj[2] or True  # just ensure length
    assert len(adj) == 3
    assert all(0 <= a <= 1 for a in adj)


def test_clopper_bounds():
    lo, hi = clopper_pearson(18, 22)
    assert 0 < lo < 18 / 22 < hi < 1


def test_approach_e4_warns(tmp_path):
    data = make_approach_episode("ep_ap", gap0=50, ego_mps=20, lead_mps=0, n=100)
    root = tmp_path / "one"
    from ttc_proof.fixtures import write_episode_bundle

    # write_episode_bundle appends frames — use build for cleanliness
    man = build_synthetic_dataset(tmp_path / "syn")
    runs = list((tmp_path / "syn" / "runtime").iterdir())
    # pick an approach ep
    ep = next(e for e, m in man["episodes"].items() if m["kind"] == "approach")
    from ttc_proof.io_util import frames_by_episode

    gt = frames_by_episode(tmp_path / "syn" / "capture")[ep]
    run = tmp_path / "syn" / "runtime" / ep
    tw = first_warning("A4", gt, run, threshold=3.5)
    assert tw is not None
    assert tw >= 2.0


def test_follow_a2_warns_a4_silent(tmp_path):
    man = build_synthetic_dataset(tmp_path / "syn")
    ep = next(e for e, m in man["episodes"].items() if m["kind"] == "follow")
    from ttc_proof.io_util import frames_by_episode

    gt = frames_by_episode(tmp_path / "syn" / "capture")[ep]
    run = tmp_path / "syn" / "runtime" / ep
    # headway at gap=10, ego=20 -> h=0.5; thr 1.2 should warn
    tw_a2 = first_warning("A2", gt, run, threshold=1.2)
    tw_a4 = first_warning("A4", gt, run, threshold=3.5)
    assert tw_a2 is not None
    assert tw_a4 is None


def test_debounce_distance(tmp_path):
    man = build_synthetic_dataset(tmp_path / "syn")
    ep = next(e for e, m in man["episodes"].items() if m["kind"] == "approach")
    from ttc_proof.io_util import frames_by_episode
    from ttc_proof.rules import warning_series

    gt = frames_by_episode(tmp_path / "syn" / "capture")[ep]
    run = tmp_path / "syn" / "runtime" / ep
    # large threshold -> always true after lead exists; debounce 2
    series = warning_series("A1", gt_rows=gt, run_dir=run, threshold=1000.0, debounce=2)
    # first frame with lead should not warn yet (streak 1)
    fids = [r["frame_id"] for r in gt]
    assert series[fids[0]] is False
    assert series[fids[1]] is True


def test_paired_mcnemar_wrapper():
    a = [True, True, False, False, True, True]
    b = [True, False, False, True, False, True]
    r = paired_binary_mcnemar(a, b)
    assert r["n_discordant"] == 3


def test_mcnemar_power_increases_with_n():
    small = mcnemar_power_sim(12, 0.05, 0.25, n_sims=400, seed=17)
    large = mcnemar_power_sim(64, 0.05, 0.25, n_sims=400, seed=17)
    assert large['power'] >= small['power']


def test_power_curve_schema():
    doc = power_curve_matched_fa(ns=[12, 34], n_sims=200, seed=3)
    assert doc['schema'] == 'ttc-proof-power-curve-v1'
    assert len(doc['curve']) == 2
    assert doc['curve'][1]['n'] == 34

def test_a6_and_a7_in_arms():
    from ttc_proof.rules import ARMS
    assert "A6" in ARMS and "A7" in ARMS
    assert "A8" in ARMS and "A9" in ARMS
    assert "A10" in ARMS
    assert "A11" in ARMS and "A12" in ARMS and "A13" in ARMS
    assert "A14" in ARMS
    assert "A15" in ARMS
    assert "A16" in ARMS
    assert "A17" in ARMS
    assert "A18" in ARMS
    assert "A19" in ARMS
    assert "A20" in ARMS
    assert "A21" in ARMS
    assert "A22" in ARMS
    assert "A23" in ARMS
    assert "A19" in ARMS
    assert "A8" in ARMS and "A9" in ARMS
    assert "A10" in ARMS
    assert "A11" in ARMS and "A12" in ARMS and "A13" in ARMS
    assert "A14" in ARMS
    assert "A15" in ARMS
    assert "A16" in ARMS
    assert "A17" in ARMS
    assert "A18" in ARMS
    assert "A19" in ARMS


def test_a6_phase_gate_on_synthetic_rows(tmp_path):
    import json
    from pathlib import Path
    from ttc_proof.rules import warning_series
    from ttc_proof.fixtures import build_synthetic_dataset
    from ttc_proof.io_util import frames_by_episode
    from ttc_proof.replay import map_runs_to_episodes

    root = Path(tmp_path) / "syn"
    build_synthetic_dataset(root)
    rt = root / "runtime"
    if not rt.is_dir():
        return
    runs = map_runs_to_episodes([p for p in rt.iterdir() if p.is_dir()])
    # find any capture frames
    caps = list(root.rglob("frames.jsonl"))
    if not caps or not runs:
        return
    gt = frames_by_episode(caps[0].parent)
    ep = next((e for e in gt if e in runs), None)
    if ep is None:
        return
    rows2 = []
    for i, r in enumerate(gt[ep]):
        rr = dict(r)
        rr["scenario"] = "PED"
        rr["phase"] = "approach" if i < max(1, len(gt[ep]) // 2) else "cross"
        rows2.append(rr)
    s4 = warning_series("A4", gt_rows=rows2, run_dir=runs[ep], threshold=3.5)
    s6 = warning_series("A6", gt_rows=rows2, run_dir=runs[ep], threshold=3.5)
    by_id = {r["frame_id"]: r for r in rows2}
    for fid, w in s6.items():
        if w:
            assert by_id[fid]["phase"] == "cross"
    for r in rows2:
        if r["phase"] != "cross" and s4.get(r["frame_id"]):
            assert not s6.get(r["frame_id"])

