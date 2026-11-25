"""amendment 64: tier_label_page.py and tier_eval.py on synthetic data only."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import tier_eval as te  # noqa: E402
import tier_label_page as tlp  # noqa: E402

SEG = "20261004_000001"


# ------------------------------------------------------------------ tier_label_page
def make_source(base: Path, name: str, rows: list[tuple], with_clip: bool = True) -> Path:
    """rows: (onset_id, label, threat_developed, clip_exists). Returns the csv path."""
    d = base / name
    (d / "clips").mkdir(parents=True)
    path = d / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["onset_id", "segment", "t_s", "clip", "label", "threat_developed", "note"])
        for k, (oid, label, threat, exists) in enumerate(rows):
            w.writerow([oid, SEG, f"{10 + k}.0", f"clips/{oid}.mp4", label, threat, ""])
            if exists and with_clip:
                (d / "clips" / f"{oid}.mp4").write_bytes(b"clip-" + oid.encode())
    return path


def three_sources(tmp_path: Path) -> list[Path]:
    s1 = make_source(tmp_path, "s1", [("a1", "valid", "y", True), ("a2", " Valid ", "Y ", True), ("a3", "invalid", "", True),
                                      ("a4", "valid", "n", True), ("a5", "valid", "y", False)])
    s2 = make_source(tmp_path, "s2", [("a1", "valid", "y", True), ("b1", "valid", "y", True), ("b2", "valid", "y", True),
                                      ("b3", "valid", "y", True), ("b4", "valid", "y", True), ("b5", "unsure", "y", True)])
    s3 = make_source(tmp_path, "s3", [(f"c{i}", "valid", "y", True) for i in range(1, 6)])
    return [s1, s2, s3]


def run_page(srcs, out, *extra):
    argv = [a for s in srcs for a in ("--src", str(s))] + ["--out", str(out), *extra]
    return tlp.main(argv)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_page_filter_dedupe_sample(tmp_path):
    srcs = three_sources(tmp_path)
    out = tmp_path / "out"
    assert run_page(srcs, out) == 0
    rows = read_csv(out / "labels.csv")
    ids = [r["onset_id"] for r in rows]
    # valid + threat y, deduplicated: a1 a2 a5 + b1..b4 + c1..c5
    assert sorted(ids) == sorted(["a1", "a2", "a5", "b1", "b2", "b3", "b4"] + [f"c{i}" for i in range(1, 6)])
    assert len(ids) == len(set(ids)) == 12
    assert list(rows[0].keys()) == ["onset_id", "segment", "t_s", "clip", "tier", "note"]
    assert all(r["tier"] == "" and r["note"] == "" for r in rows)
    assert ids != sorted(ids)  # shuffled, deterministic
    sample = read_csv(out / "sample20.csv")
    assert len(sample) == round(0.2 * 12)
    assert {r["onset_id"] for r in sample} <= set(ids)
    assert (out / "clips" / "a1.mp4").read_bytes() == b"clip-a1"
    assert not (out / "clips" / "a5.mp4").exists()  # missing clip kept as a row
    html = (out / "label.html").read_text(encoding="utf-8")
    assert "tier64_label.html" in html and "imminent" in html and SEG not in html.split("<script>")[0]
    assert (out / "README.md").is_file()


def test_page_is_deterministic(tmp_path):
    srcs = three_sources(tmp_path)
    run_page(srcs, tmp_path / "o1")
    run_page(srcs, tmp_path / "o2")
    assert (tmp_path / "o1" / "labels.csv").read_text() == (tmp_path / "o2" / "labels.csv").read_text()
    assert (tmp_path / "o1" / "sample20.csv").read_text() == (tmp_path / "o2" / "sample20.csv").read_text()


def test_page_refuses_to_overwrite_filled_labels(tmp_path):
    srcs = three_sources(tmp_path)
    out = tmp_path / "out"
    assert run_page(srcs, out) == 0
    rows = read_csv(out / "labels.csv")
    rows[0]["tier"] = "imminent"
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    before = (out / "labels.csv").read_text(encoding="utf-8")
    assert run_page(srcs, out) == 1
    assert (out / "labels.csv").read_text(encoding="utf-8") == before


def test_page_retest(tmp_path):
    srcs = three_sources(tmp_path)
    out = tmp_path / "out"
    assert run_page(srcs, out, "--retest") == 0
    sample = [r["onset_id"] for r in read_csv(out / "sample20.csv")]
    re_rows = read_csv(out / "labels_retest.csv")
    assert sorted(r["onset_id"] for r in re_rows) == sorted(sample)
    assert all(r["tier"] == "" for r in re_rows)
    html = (out / "label_retest.html").read_text(encoding="utf-8")
    assert "tier64_label_retest.html" in html and "labels_retest.csv" in html


# ------------------------------------------------------------------ tier_eval
def lead_tracks(levels, ttc=2.0, rng=10.0, v2m=10.0, step_ms=100) -> pd.DataFrame:
    n = len(levels)
    return pd.DataFrame({"video_ms": np.arange(n) * step_ms, "is_lead": 1, "level": levels,
                         "ttc_s": ttc, "range_m": rng, "v2m_m": v2m})


def test_audible_onset_at_level_2_transition():
    tr = lead_tracks([0, 0, 1, 1, 2, 2, 1, 0], ttc=1.4, rng=9.0, v2m=9.5)
    on = te.audible_onsets(tr)
    assert len(on) == 1
    assert on[0]["t"] == pytest.approx(0.4)
    assert on[0]["ttc"] == pytest.approx(1.4) and on[0]["range_m"] == pytest.approx(9.0) and on[0]["v2m_m"] == pytest.approx(9.5)


def test_audible_ignores_non_lead_uses_max_level_and_clusters():
    tr = lead_tracks([0, 1, 2, 2, 0, 2, 2, 0])
    other = pd.DataFrame({"video_ms": [200, 500], "is_lead": 0, "level": 2, "ttc_s": 1.0, "range_m": 5.0, "v2m_m": 5.0})
    dup = pd.DataFrame({"video_ms": [100], "is_lead": 1, "level": 0, "ttc_s": 2.0, "range_m": 10.0, "v2m_m": 10.0})
    on = te.audible_onsets(pd.concat([tr, other, dup], ignore_index=True))
    # second 0 -> 2 transition at 0.5 s is within 1.0 s of the first (0.2 s): same cluster
    assert [round(o["t"], 3) for o in on] == [0.2]
    far = lead_tracks([0, 2, 0] + [0] * 20 + [0, 2, 0])
    assert len(te.audible_onsets(far)) == 2


def test_a_req_filter():
    a = te.a_req(range_m=8.0, v2m_m=8.0, ttc_s=1.2)  # v_close 6.667, denominator 2 * 6
    assert a == pytest.approx((8.0 / 1.2) ** 2 / 12.0)
    on = {"t": 1.0, "ttc": 1.2, "range_m": 8.0, "v2m_m": 8.0}
    assert te.keep("I0", on) and te.keep("I1_A2", on) and te.keep("I1_A3", on) and not te.keep("I1_A4", on)
    assert te.a_req(1.0, 5.0, 2.0) == pytest.approx(2.5 ** 2 / (2 * 0.5))  # range - 2 floored at 0.5
    for bad in ({"ttc": float("nan")}, {"range_m": float("nan")}, {"v2m_m": float("nan")}, {"ttc": 0.0}):
        o = {**on, **bad}
        assert not te.keep("I1_A2", o) and te.keep("I0", o)


def test_matching_window():
    lt = np.array([4.0, 11.0])
    assert te.match_label(10.0, np.array([4.0])) == 0          # t_aud - 6
    assert te.match_label(10.0, np.array([3.9])) == -1
    assert te.match_label(10.0, np.array([11.0])) == 0         # t_aud + 1
    assert te.match_label(10.0, np.array([11.1])) == -1
    assert te.match_label(10.0, lt) == 1                       # the latest t_s wins
    assert te.match_label(10.0, np.zeros(0)) == -1


def test_unmatched_audible_counts_invalid():
    seg_labels = pd.DataFrame({"t_s": [10.0], "kind": ["valid"], "tier": ["imminent"]})
    onsets = [{"t": 10.5, "ttc": 1.2, "range_m": 8.0, "v2m_m": 8.0}, {"t": 80.0, "ttc": 1.2, "range_m": 8.0, "v2m_m": 8.0}]
    r = te.score_segment("I0", onsets, seg_labels, 100.0)
    assert r["audible"] == 2 and r["invalid"] == 1 and r["unlabelled"] == 1
    assert r["imminent_total"] == 1 and r["imminent_caught"] == 1 and r["imminent_missed"] == 0
    assert r["ttc_first"] == [1.2]
    r4 = te.score_segment("I1_A4", onsets, seg_labels, 100.0)  # a_req 3.7 < 4: both dropped
    assert r4["audible"] == 0 and r4["imminent_missed"] == 1 and r4["invalid"] == 0


def test_kappa():
    assert te.cohen_kappa(["imminent", "advisory", "advisory"], ["imminent", "advisory", "advisory"]) == 1.0
    assert te.cohen_kappa(["imminent", "imminent"], ["imminent", "imminent"]) == 1.0
    assert np.isnan(te.cohen_kappa([], []))
    k = te.cohen_kappa(["imminent", "imminent", "advisory", "advisory"], ["imminent", "advisory", "imminent", "advisory"])
    assert k == pytest.approx(0.0)
    assert te.cohen_kappa(["imminent", "advisory"], ["advisory", "imminent"]) == pytest.approx(-1.0)


def write_s0(root: Path, seg: str) -> None:
    """100 s lead track at 100 ms: onset A at 10.0 (level 1) -> 2 at 10.5; onset B at 50.0 -> 2 at 50.5 (far, slow closing)."""
    ms = np.arange(0, 100000, 100)
    level = np.zeros(len(ms), int)
    ttc = np.full(len(ms), 3.0)
    rng = np.full(len(ms), 30.0)
    v2m = np.full(len(ms), 30.0)
    for t0, tt, r in ((10.0, 1.2, 8.0), (50.0, 3.0, 40.0)):
        level[(ms >= t0 * 1000) & (ms < (t0 + 0.5) * 1000)] = 1
        z = (ms >= (t0 + 0.5) * 1000) & (ms < (t0 + 1.0) * 1000)
        level[z] = 2
        zone = (ms >= t0 * 1000) & (ms < (t0 + 1.0) * 1000)
        ttc[zone], rng[zone], v2m[zone] = tt, r, r
    d = root / f"base_T_{seg}_x"
    d.mkdir(parents=True)
    pd.DataFrame({"video_ms": ms, "is_lead": 1, "level": level, "ttc_s": ttc, "range_m": rng, "v2m_m": v2m}).to_csv(d / "tracks.csv", index=False)


def test_tier_eval_end_to_end(tmp_path):
    s0 = tmp_path / "s0"
    write_s0(s0, SEG)
    labels = tmp_path / "labels_in.csv"
    pd.DataFrame({"onset_id": ["L1", "L2", "L3"], "segment": [SEG] * 3, "t_s": [10.0, 50.0, 80.0],
                  "label": ["valid", "invalid", "valid"], "threat_developed": ["y", "", "y"]}).to_csv(labels, index=False)
    tiers = tmp_path / "tiers.csv"
    pd.DataFrame({"onset_id": ["L1", "L3"], "segment": [SEG] * 2, "t_s": [10.0, 80.0], "clip": ["", ""],
                  "tier": ["imminent", "advisory"], "note": ["", ""]}).to_csv(tiers, index=False)
    out = tmp_path / "out"
    assert te.main(["--tiers", str(tiers), "--labels", str(labels), "--s0", str(s0), "--out", str(out), "--loso"]) == 0
    res = json.loads((out / "tier_eval.json").read_text())
    assert (out / "tier_rows.csv").is_file()
    assert res["tier_counts"]["imminent"] == 1 and res["tier_counts"]["advisory"] == 1
    assert res["s0_level1"]["onsets"] == 2 and res["s0_level1"]["invalid"] == 1
    r = res["rules"]
    assert r["I0"]["audible_onsets"] == 2 and r["I0"]["audible_invalid"] == 1
    assert r["I0"]["imminent_total"] == 1 and r["I0"]["imminent_caught"] == 1 and r["I0"]["median_ttc_first_s"] == pytest.approx(1.2)
    assert r["I0"]["advisory_total"] == 1 and r["I0"]["advisory_audible"] == 0
    assert r["I1_A2"]["audible_onsets"] == 2          # a_req 3.7 and 2.3 both >= 2
    assert r["I1_A3"]["audible_onsets"] == 1 and r["I1_A3"]["audible_invalid"] == 0 and r["I1_A3"]["imminent_missed"] == 0
    assert r["I1_A4"]["audible_onsets"] == 0 and r["I1_A4"]["imminent_missed"] == 1
    assert res["retest"]["status"] == "pending"
    g = res["loso"]["gate"]
    assert g["c4_kappa_ge_0.6"] == "pending"
    assert set(g) == {"c1_no_imminent_without_audible", "c2_invalid_per_h_le_half_s0", "c3_median_ttc_ge_1s", "c4_kappa_ge_0.6", "pass"}


def test_retest_kappa_from_file(tmp_path):
    tiers = pd.DataFrame({"onset_id": ["x1", "x2", "x3", "x4"], "tier": ["imminent", "advisory", "unsure", "advisory"]})
    rt = tmp_path / "labels_retest.csv"
    pd.DataFrame({"onset_id": ["x1", "x2", "x3", "x4"], "tier": ["imminent", "advisory", "advisory", ""]}).to_csv(rt, index=False)
    k = te.retest_kappa(tiers, rt)
    assert k["status"] == "done" and k["n"] == 2 and k["kappa"] == 1.0   # x3 unsure and x4 empty are excluded
    assert te.retest_kappa(tiers, None)["status"] == "pending"
