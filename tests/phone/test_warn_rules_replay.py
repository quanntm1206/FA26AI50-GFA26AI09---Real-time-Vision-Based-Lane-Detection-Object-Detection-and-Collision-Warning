"""amendment 19: app warning mirror + P_vru3 / U1 (scripts/phone/warn_rules_replay.py). Synthetic data only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()
KF = P["kf"]


def closing_track(n: int = 20, z0: float = 15.0, closing: float = 5.0, *, tid: int = 1, lead: int = 0, rng: float = 30.0,
                  cls: str = "car") -> pd.DataFrame:
    """Constant closing speed at 10 Hz: v2m z = z0 - closing * t, box height h = 100 * z0 / z."""
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    return pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": cls, "y1": 0.0, "y2": 100.0 * z0 / z, "v2m_m": z,
                         "range_m": rng, "is_lead": lead, "predicted": 0, "level": 0, "ttc_s": np.nan})


def test_scale_ekf_golden_constant_closing():
    n = 21
    t = np.arange(n) / 10.0
    z = 20.0 - 5.0 * t
    h = 100.0 * 20.0 / z
    ekf = wr.ScaleEkf(KF)
    sigma = []
    for k in range(n):
        ekf.step(float(t[k]), float(h[k]), float(z[k]))
        sigma.append(ekf.sigma_rate)
    # rate after 15 steps
    filt = wr.TtcEkfH(P)
    res = [filt.update(k, [(1, float(h[k]), float(z[k]))])[0] for k in range(n)]
    true_rate = 5.0 / z[14]
    assert abs(res[14][2] / true_rate - 1.0) < 0.10
    # min_age: the first min_age - 1 rows have no rate
    assert all(r[2] is None and r[0] is None for r in res[: KF["min_age"] - 1])
    assert res[KF["min_age"] - 1][2] is not None
    # sigma_rate falls while the filter converges; afterwards it only follows the slowly growing process noise (sigma_a / z)
    assert sigma[3] > sigma[4] > sigma[5]
    assert all(sigma[k + 1] <= sigma[k] * 1.05 for k in range(3, 14))
    assert sigma[14] < sigma[3]


def test_hysteresis_levels_and_hold():
    hy = wr.TtcHysteresis(P["warn_s"], P["critical_s"], KF["warn_off_s"], KF["critical_off_s"], KF["min_hold_s"])
    seq = [(0.0, 0.0, 0),
           (0.1, 0.38, 1),          # >= 1/2.7 -> warning
           (0.2, 1 / 3.0, 1),       # between off (1/3.2) and on (1/2.7): stays 1
           (0.3, 0.2, 1),           # below off, held (0.2 s since the change < 0.5 s)
           (0.5, 0.2, 1),           # 0.4 s
           (0.7, 0.2, 0),           # 0.6 s -> drops
           (0.8, 1 / 1.4, 2),       # >= 1/1.5 -> critical
           (0.9, 0.6, 2),           # above critical off (1/1.8)
           (1.0, 0.4, 2),           # warning range but held 0.2 s
           (1.4, 0.4, 1),           # 0.6 s -> 2 drops to 1
           (1.5, None, 1),          # None -> target 0, held 0.1 s
           (2.0, None, 0)]
    for t, x, lv in seq:
        assert hy.step(x, t) == lv, (t, x)
    assert wr.TtcHysteresis(2.7, 1.5, 3.2, 1.8, 0.5).step(1 / 2.7, 0.0) == 1    # exactly on the threshold


def test_u1_equals_base_with_zero_sigma_and_never_warns_with_large_sigma(monkeypatch):
    tr = closing_track()
    lv0, ttc0 = wr.mirror(tr, P, "base")
    assert lv0.max() >= 1 and np.isfinite(ttc0).any()
    monkeypatch.setattr(wr.ScaleEkf, "sigma_rate", property(lambda self: 0.0))
    lv1, ttc1 = wr.mirror(tr, P, "U1")
    assert np.array_equal(lv1, lv0) and np.array_equal(ttc1, ttc0, equal_nan=True)
    monkeypatch.setattr(wr.ScaleEkf, "sigma_rate", property(lambda self: 1e6))
    lv2, _ = wr.mirror(tr, P, "U1")
    assert lv2.max() == 0


def test_lead_stage_gate():
    assert wr.stage_gate(45.0, 5.0) is None                     # beyond 40 m
    assert wr.stage_gate(None, 5.0) is None                     # no range
    assert wr.stage_gate(30.0, 1.0) is None                     # closing 30 m/s > 25
    assert wr.stage_gate(30.0, 2.0) == 2.0                      # closing 15 m/s
    assert wr.stage_gate(30.0, 0.0) is None and wr.stage_gate(0.0, 0.0) == 0.0
    assert wr.gate_lead(2, 5.0, 45.0) == (0, None)
    assert wr.gate_lead(2, 1.0, 30.0) == (0, None)
    assert wr.gate_lead(1, 2.0, 30.0) == (1, 2.0)
    assert wr.gate_lead(1, None, 30.0) == (0, None)             # the lead row has no level without a gated ttc
    far = wr.mirror(closing_track(lead=1, rng=45.0), P, "base")
    assert far[0].max() == 0 and np.isnan(far[1]).all()
    near_not_lead = wr.mirror(closing_track(lead=0, rng=45.0), P, "base")
    assert near_not_lead[0].max() >= 1                          # same track, not the lead: hysteresis level, ttc ungated


def test_feed_det_skips_predicted_rows():
    tr = closing_track()
    tr["predicted"] = 1
    lv, ttc = wr.mirror(tr, P, "base", feed="det")
    assert lv.max() == 0 and np.isnan(ttc).all()
    lv_all, _ = wr.mirror(tr, P, "base", feed="all")
    assert lv_all.max() >= 1
    no_v2m = tr.assign(v2m_m=np.nan, predicted=0)
    lv2, ttc2 = wr.mirror(no_v2m, P, "base")
    assert lv2.max() == 0 and np.isnan(ttc2).all()


def test_p_vru3_persistence_per_track():
    def df(cls, levels, tid=1, start=0):
        return pd.DataFrame({"track_id": tid, "cls": cls, "video_ms": [start + 100 * i for i in range(len(levels))], "level": levels})

    assert wr.persist_levels(df("pedestrian", [1, 1, 0, 1, 1, 1])).tolist() == [0, 0, 0, 0, 0, 1]
    assert wr.persist_levels(df("car", [1, 1, 0, 1, 1, 1])).tolist() == [1, 1, 0, 1, 1, 1]
    a = df("pedestrian", [1, 1, 1], tid=1, start=0)
    b = df("rider", [1, 0, 1], tid=2, start=50)
    both = pd.concat([a, b]).sort_values("video_ms", kind="stable").reset_index(drop=True)   # interleaved: a, b, a, b, a, b
    out = wr.persist_levels(both)
    assert out[both.track_id.to_numpy() == 1].tolist() == [0, 0, 1]
    assert out[both.track_id.to_numpy() == 2].tolist() == [0, 0, 0]
    # rows out of time order: the order is video_ms, not the row order
    rev = df("pedestrian", [1, 1, 1, 0]).iloc[::-1].reset_index(drop=True)      # time order 1,1,1,0 -> 0,0,1,0
    assert wr.persist_levels(rev).tolist() == [0, 1, 0, 0]


def test_end_to_end(tmp_path):
    n = 25
    run = tmp_path / "runs" / "runA"
    run.mkdir(parents=True)
    t1 = closing_track(n, lead=1, rng=30.0, tid=1, cls="car")
    t2 = closing_track(n, z0=40.0, closing=0.0, lead=0, rng=40.0, tid=2, cls="pedestrian")
    rows = pd.concat([t1, t2]).sort_values("video_ms", kind="stable").reset_index(drop=True)
    rows["level"] = [1 if (r.track_id == 2 and 5 <= r.video_ms // 100 <= 12) else 0 for r in rows.itertuples()]
    rows["ttc_s"] = np.where(rows.track_id == 1, 3.0, np.nan)
    cols = pd.DataFrame({"t_ns": rows.video_ms * 1_000_000, "frame_id": rows.video_ms // 100, "video_ms": rows.video_ms,
                         "track_id": rows.track_id, "cls": rows.cls, "conf": 0.9, "x1": 0.0, "y1": rows.y1, "x2": 50.0, "y2": rows.y2,
                         "range_m": rows.range_m, "v2m_m": rows.v2m_m, "ttc_s": rows.ttc_s, "level": rows.level,
                         "is_lead": rows.is_lead, "fuc_status": "", "predicted": 0})
    cols.to_csv(run / "tracks.csv", index=False)
    (run / "headless.json").write_text(json.dumps({"fps": 10}), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({"settings": {"run_config": {"lead": "orig", "ttc": "ekf_h"}}}), encoding="utf-8")
    out = tmp_path / "out"

    assert wr.main(["--runs", str(run.parent), "--out", str(out)]) == 0

    for v in wr.VARIANTS:
        d = out / f"{v}_runA"
        assert (d / "tracks.csv").is_file() and (d / "headless.json").is_file()
        rj = json.loads((d / "run.json").read_text(encoding="utf-8"))
        assert rj["settings"]["run_config"]["lead"] == f"rep_{v}" and rj["settings"]["run_config"]["ttc"] == "ekf_h"
        got = pd.read_csv(d / "tracks.csv")
        assert list(got.columns) == list(cols.columns) and len(got) == len(cols)
    p3 = pd.read_csv(out / "P_vru3_runA" / "tracks.csv")
    assert p3.loc[(p3.track_id == 2) & (p3.video_ms == 500), "level"].item() == 0          # 1st of the run
    assert p3.loc[(p3.track_id == 2) & (p3.video_ms == 700), "level"].item() == 1          # 3rd consecutive
    chk = json.loads((out / "mirror_check.json").read_text(encoding="utf-8"))
    assert chk["total"]["rows"] == len(cols) and chk["per_run"]["runA"]["rows"] == len(cols)
    for m in (chk["total"], chk["per_run"]["runA"]):
        assert 0.0 <= m["level_agree"] <= 1.0 and 0.0 <= m["ttc_presence_agree"] <= 1.0


def test_cli_prints_one_json_line_and_selects_variants(tmp_path, capsys):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    tr = closing_track(12)
    tr.assign(t_ns=0, frame_id=0, conf=0.9, x1=0.0, x2=50.0, fuc_status="").to_csv(run / "tracks.csv", index=False)
    (run / "headless.json").write_text("{}", encoding="utf-8")
    (run / "run.json").write_text("{}", encoding="utf-8")
    assert wr.main(["--runs", str(run.parent), "--out", str(tmp_path / "o"), "--variants", "base,U1", "--feed", "det"]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    res = json.loads(line)
    assert res["runs_written"] == 2 and "level_agree" in res["mirror_check"]
    assert not (tmp_path / "o" / "P_vru3_r1").exists()


def test_u1_z_option_names_and_monotone(tmp_path):
    """amendment 21: --u1-z writes U1z<z> folders; a smaller z never warns on fewer rows than a larger z."""
    import json as _json
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    n = 30
    h = [100 * 20 / (20 - 0.5 * i / 10 * 5) for i in range(n)]
    df = pd.DataFrame({"t_ns": range(n), "frame_id": range(n), "video_ms": [100 * i for i in range(n)], "track_id": 1, "cls": "car",
                       "conf": 0.9, "x1": 0.0, "y1": 0.0, "x2": 50.0, "y2": h, "range_m": [20 - 0.25 * i for i in range(n)],
                       "v2m_m": [20 - 0.25 * i for i in range(n)], "ttc_s": np.nan, "level": 0, "is_lead": 1, "fuc_status": "",
                       "predicted": 0})
    df.to_csv(run / "tracks.csv", index=False)
    (run / "run.json").write_text(_json.dumps({"settings": {"run_config": {}}}), encoding="utf-8")
    p = wr.load_params()
    lv = {z: wr.mirror(df, p, "U1", u1_z=z)[0] for z in (0.25, 0.5, 1.0)}
    assert (lv[0.25] >= lv[0.5]).all() and (lv[0.5] >= lv[1.0]).all() or lv[0.25].sum() >= lv[1.0].sum()
    wr.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--variants", "U1", "--u1-z", "0.5"])
    rj = _json.loads((tmp_path / "out" / "U1z0.5_r1" / "run.json").read_text(encoding="utf-8"))
    assert rj["settings"]["run_config"]["lead"] == "rep_U1z0.5"


def test_vru_range_gate_only_far_vru_rows():
    tr = pd.DataFrame({"cls": ["pedestrian", "pedestrian", "car", "rider"], "range_m": [12.0, 30.0, 30.0, None]})
    out = wr.vru_range_gate(tr, np.array([1, 2, 1, 1]), 20.0)
    assert out.tolist() == [1, 0, 1, 0]
