"""amendment 59: scripts/phone/loso_eval.py on synthetic replay folders with known answers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import loso_eval as le  # noqa: E402

SEGS = ["20261004_000001", "20261004_000002", "20261004_000003"]


def write_run(root: Path, seg: str, onsets, dur=100.0, ttc=2.0):
    """Lead rows every 100 ms; level 1 for 0.5 s after each onset time; a non-lead row is added to prove the filter."""
    ms = np.arange(0, int(dur * 1000), 100)
    lv = np.zeros(len(ms), int)
    for t in onsets:
        lv[(ms >= t * 1000) & (ms < t * 1000 + 500)] = 1
    tr = pd.DataFrame({"video_ms": ms, "is_lead": 1, "level": lv, "ttc_s": np.where(lv > 0, ttc, np.nan)})
    d = root / f"base_T_{seg}_x"
    d.mkdir(parents=True)
    tr.to_csv(d / "tracks.csv", index=False)


def tree(tmp_path, s0, points):
    """s0: {seg: [onset times]}; points: {fix: {point: {seg: [times] or (times, ttc)}}}."""
    rp = tmp_path / "replay"
    for seg, o in s0.items():
        write_run(rp / "S0", seg, o)
    for fix, pts in points.items():
        for pn, per in pts.items():
            for seg in s0:
                v = per.get(seg, [])
                t, ttc = v if isinstance(v, tuple) else (v, 2.0)
                write_run(rp / fix / pn, seg, t, ttc=ttc)
    return rp


def labels(tmp_path, rows, name="lab.csv"):
    p = tmp_path / name
    pd.DataFrame(rows, columns=["segment", "t_s", "label", "threat_developed"]).to_csv(p, index=False)
    return p


def std_labels(tmp_path):
    rows = []
    for s in SEGS:
        rows += [(s, 10.0, "valid", "y"), (s, 20.0, "invalid", "n"), (s, 30.0, "invalid", "n")]
    return labels(tmp_path, rows)


S0 = {s: [10.0, 20.0, 30.0] for s in SEGS}


def test_known_answer_pass(tmp_path):
    rp = tree(tmp_path, S0, {"S14": {"a0": {s: [10.0, 20.0, 30.0] for s in SEGS},         # identity
                                     "a1": {s: [10.0] for s in SEGS},                      # removes both invalid, keeps the valid
                                     "a2": {s: [] for s in SEGS}}})                        # loses the valid
    out, unl = le.evaluate(rp, le.load_labels([std_labels(tmp_path)]))
    f = out["fixes"]["S14"]
    assert out["S0"]["invalid"] == 6 and out["S0"]["valid_threat"] == 3 and len(unl) == 0
    assert set(f["chosen"].values()) == {"a1"}
    assert (f["invalid_removed"], f["valid_lost"], f["score"], f["invalid"]) == (6, 0, 6, 0)
    assert f["gate"]["pass"] and f["max_lost_in_segment"] == 0
    assert out["hours"] == pytest.approx(3 * 99.9 / 3600)


def test_gate_fails_on_net_loss_and_returns_the_least_bad_point(tmp_path):
    rp = tree(tmp_path, S0, {"S12": {"m2": {s: [20.0, 30.0] for s in SEGS}}})              # only point loses every valid threat
    out, _ = le.evaluate(rp, le.load_labels([std_labels(tmp_path)]))
    f = out["fixes"]["S12"]
    assert f["valid_lost"] == 3 and f["invalid_removed"] == 0 and f["score"] == -30 and not f["gate"]["pass"]


def test_gate_fails_when_one_segment_loses_two(tmp_path):
    rows = [(s, t, "valid", "y") for s in SEGS for t in (10.0,)] + [(s, t, "invalid", "n") for s in SEGS for t in (20.0, 30.0)]
    rows += [(SEGS[0], 40.0, "valid", "y")]
    s0 = {s: [10.0, 20.0, 30.0] for s in SEGS}
    s0[SEGS[0]] = [10.0, 20.0, 30.0, 40.0]
    # point removes 2 invalid in each segment; in seg 1 it also loses both valid threats; others keep theirs
    pt = {SEGS[0]: [], SEGS[1]: [10.0], SEGS[2]: [10.0]}
    rp = tree(tmp_path, s0, {"S13": {"p": pt}})
    out, _ = le.evaluate(rp, le.load_labels([labels(tmp_path, rows)]))
    f = out["fixes"]["S13"]
    assert f["lost_per_segment"][SEGS[0]] == 2 and f["max_lost_in_segment"] == 2
    assert f["invalid_removed"] == 6 and f["valid_lost"] == 2 and f["score"] == 6 - 20
    assert not f["gate"]["pass"]


def test_loso_chooses_on_training_segments_only(tmp_path):
    # point "good" is great on seg 2 and 3 but loses a valid threat on seg 1; "safe" removes one invalid everywhere
    good = {SEGS[0]: [20.0], SEGS[1]: [10.0], SEGS[2]: [10.0]}
    safe = {s: [10.0, 20.0] for s in SEGS}
    rp = tree(tmp_path, S0, {"S14": {"good": good, "safe": safe}})
    out, _ = le.evaluate(rp, le.load_labels([std_labels(tmp_path)]))
    f = out["fixes"]["S14"]
    assert f["chosen"] == {SEGS[0]: "good", SEGS[1]: "safe", SEGS[2]: "safe"}
    # fold 1 trains on segs 2, 3: good +2 +2 beats safe +1 +1; folds 2 and 3 train on seg 1 (good: removed 1 - 10 x lost 1 = -9) -> safe
    assert (f["invalid_removed"], f["valid_lost"], f["score"]) == (3, 1, -7) and f["lost_per_segment"][SEGS[0]] == 1


def test_pick_point_tie_breaks():
    r = lambda removed, lost, n: {"removed": removed, "lost": lost, "n": n}      # noqa: E731
    res = {"a": {"s1": r(2, 0, 5)}, "b": {"s1": r(2, 0, 7)}, "c": {"s1": r(12, 1, 3)}}   # c: 12 - 10 = 2 = tie in score, but lost 1
    assert le.pick_point(["a", "b", "c"], res, ["s1"]) == "b"                           # fewer lost, then more onsets kept
    res2 = {"a": {"s1": r(2, 0, 5)}, "b": {"s1": r(2, 0, 5)}}
    assert le.pick_point(["a", "b"], res2, ["s1"]) == "a"                               # grid order


def test_unlabelled_scored_invalid_and_listed(tmp_path):
    s0 = {s: [10.0, 20.0, 30.0, 50.0] for s in SEGS}                                   # t = 50 has no label
    pt = {s: [10.0, 20.0, 30.0, 50.5] for s in SEGS}                                  # shifted by 0.5 s: still no label within 1 s
    pt2 = {s: [10.0, 20.0, 30.0] for s in SEGS}                                       # drops it
    rp = tree(tmp_path, s0, {"S13": {"p": pt, "q": pt2}})
    out, unl = le.evaluate(rp, le.load_labels([std_labels(tmp_path)]))
    assert out["S0"]["invalid"] == 9 and out["S0"]["unlabelled_counted_invalid"] == 3
    assert len(unl) == 3 and set(unl.segment) == set(SEGS)
    assert unl.variants.iloc[0] == "S0;S13/p"                                         # the 50.0 and 50.5 onsets are one cluster
    assert out["fixes"]["S13"]["invalid_removed"] == 3 and set(out["fixes"]["S13"]["chosen"].values()) == {"q"}
    # with the new labels the onsets stop being unlabelled
    new = labels(tmp_path, [(s, 50.0, "valid", "y") for s in SEGS], "new.csv")
    out2, unl2 = le.evaluate(rp, le.load_labels([std_labels(tmp_path), new]))
    assert len(unl2) == 0 and out2["S0"]["invalid"] == 6 and out2["S0"]["valid_threat"] == 6
    assert out2["fixes"]["S13"]["valid_lost"] == 0 and set(out2["fixes"]["S13"]["chosen"].values()) == {"p"}   # q would lose them


def test_neutral_labels_are_not_counted(tmp_path):
    rows = [r for s in SEGS for r in ((s, 10.0, "unsure", ""), (s, 20.0, "valid", "n"), (s, 30.0, "invalid", "n"))]
    rp = tree(tmp_path, S0, {"S14": {"p": {s: [] for s in SEGS}}})
    out, _ = le.evaluate(rp, le.load_labels([labels(tmp_path, rows)]))
    assert out["S0"]["invalid"] == 3 and out["S0"]["valid_threat"] == 0
    assert out["fixes"]["S14"]["invalid_removed"] == 3 and out["fixes"]["S14"]["valid_lost"] == 0


def test_label_match_boundary(tmp_path):
    rows = [(s, 10.0, "valid", "y") for s in SEGS]
    s0 = {s: [10.9] for s in SEGS}                                                     # 0.9 s from the label: matched
    rp = tree(tmp_path, s0, {"S14": {"p": {s: [] for s in SEGS}}})
    out, _ = le.evaluate(rp, le.load_labels([labels(tmp_path, rows)]))
    assert out["S0"]["valid_threat"] == 3
    s0b = {s: [11.2] for s in SEGS}
    rp2 = tree(tmp_path / "b", s0b, {"S14": {"p": {s: [] for s in SEGS}}})
    out2, _ = le.evaluate(rp2, le.load_labels([labels(tmp_path, rows)]))
    assert out2["S0"]["valid_threat"] == 0 and out2["S0"]["unlabelled_counted_invalid"] == 3


def test_s13_ttc_gate(tmp_path):
    rp = tree(tmp_path, S0, {"S13": {"p": {s: ([10.0, 20.0, 30.0], 1.5) for s in SEGS}}})    # TTC at onset 0.5 s lower than S0's 2.0
    out, _ = le.evaluate(rp, le.load_labels([std_labels(tmp_path)]))
    f = out["fixes"]["S13"]
    assert f["median_ttc_diff_paired"] == pytest.approx(-0.5) and f["median_ttc_s0_kept"] == 2.0
    assert f["gate"]["ttc_not_lower_by_0.3s"] is False and not f["gate"]["pass"]
    rp2 = tree(tmp_path / "b", S0, {"S13": {"p": {s: ([10.0], 1.8) for s in SEGS}}})
    out2, _ = le.evaluate(rp2, le.load_labels([std_labels(tmp_path)]))
    assert out2["fixes"]["S13"]["gate"]["pass"]                                     # -0.2 s is within 0.3 s


def test_onsets_within_one_second_of_the_first_are_one_onset(tmp_path):
    d = tmp_path / "r"
    write_run(d, SEGS[0], [10.0, 10.7, 12.0])
    pt = le.load_point(d)
    assert [round(t, 1) for t, _ in pt[SEGS[0]]["onsets"]] == [10.0, 12.0]      # 10.7 merges into 10.0 (<= 1.0 s from the first)


def test_poisson_ci_and_cli(tmp_path, capsys):
    lo, hi = le.poisson_ci(78, 2.98)
    assert 20.0 < lo < 21.5 and 32.0 < hi < 33.5                                    # the S0 interval of the protocol, 20.7 - 32.7
    assert le.poisson_ci(0, 1.0)[0] == 0.0
    rp = tree(tmp_path, S0, {"S14": {"a1": {s: [10.0] for s in SEGS}}, "COMBO": {"x": {s: [10.0] for s in SEGS}}})
    out = tmp_path / "o" / "loso.json"
    unl = tmp_path / "o" / "unl.csv"
    assert le.main(["--replay", str(rp), "--labels", str(std_labels(tmp_path)), "--out", str(out), "--unlabelled", str(unl)]) == 0
    d = json.loads(out.read_text())
    assert set(d["fixes"]) == {"S14", "COMBO"} and unl.is_file()
    assert "| S14 |" in capsys.readouterr().out
