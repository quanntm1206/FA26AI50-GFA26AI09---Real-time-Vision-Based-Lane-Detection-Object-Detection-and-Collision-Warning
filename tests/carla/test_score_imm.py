import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import score_imm as si  # noqa: E402

N = 61   # 0.0 .. 6.0 s at 10 Hz


def gt_rows(hazard_fields_from=None):
    rows = []
    for k in range(N):
        t = round(k * 0.1, 1)
        r = {"episode": "E1", "t_s": t, "gt_speed_mps": 15.0, "lead_speed_mps": 5.0, "gt_gap_m": 60.0 - 9.0 * t, "scenario": "CCRb"}
        if hazard_fields_from is not None:
            r["hazard_inpath"] = t >= hazard_fields_from
            r["hazard_cam"] = [r["gt_gap_m"], 0.0, 0.0]
        rows.append(r)
    return rows


def track(rows, level_of, range_scale=1.0):
    return pd.DataFrame([{"video_ms": k * 100, "is_lead": 1, "level": level_of(k), "range_m": rows[k]["gt_gap_m"] * range_scale,
                          "v2m_m": rows[k]["gt_gap_m"] * range_scale, "ttc_s": 2.0} for k in range(len(rows))])


META = {"scenario": "CCRb", "collision": True, "collision_t_s": 6.0}


def lvl(k):
    return 0 if k < 30 else (1 if k < 45 else 2)


def test_onsets_at_rising_rows():
    rows = gt_rows()
    r = si.score_episode("E1", META, rows, track(rows, lvl))
    assert r["family"] == "LBRAKE" and r["warnable"] and r["valid"]
    assert r["t_vis"] == 0.0
    assert r["t_l1"] == 3.0 and r["t_aud"] == 4.5
    assert abs(r["lead_l1"] - 3.0) < 1e-9 and abs(r["lead_aud"] - 1.5) < 1e-9
    assert r["gt_ttc_at_l1"] is not None and r["aud_I1_A2"] is not None


def test_unmatched_lead_gives_no_onset():
    rows = gt_rows()
    r = si.score_episode("E1", META, rows, track(rows, lvl, range_scale=1.6))   # range off by 60 %
    assert r["t_l1"] is None and r["t_aud"] is None and r["lead_aud"] is None
    near = si.score_episode("E1", META, rows, track(rows, lvl, range_scale=1.2))   # within 30 %
    assert near["t_aud"] == 4.5


def test_onset_before_visibility_ignored():
    rows = gt_rows(hazard_fields_from=3.0)           # t_vis = 3.0
    r = si.score_episode("E1", META, rows, track(rows, lambda k: 0 if k < 5 else 2))
    assert r["t_vis"] == 3.0
    assert r["t_l1"] is None and r["t_aud"] is None   # the level-1/2 rise at 0.5 s is before t_vis - 0.5
    ok = si.score_episode("E1", META, rows, track(rows, lambda k: 0 if k < 26 else 2))   # 2.6 s >= 2.5 s
    assert ok["t_l1"] == 2.6 and ok["t_aud"] == 2.6


def test_no_run_has_no_onsets():
    r = si.score_episode("E1", META, gt_rows(), None)
    assert not r["has_run"] and r["t_aud"] is None


def mk(ep, fam="LBRAKE", aud=1.5, l1=2.5, avoided=None, valid=True, collision=True, warnable=True):
    return {"episode": ep, "family": fam, "valid": valid, "collision": collision, "warnable": warnable, "has_run": True,
            "lead_aud": aud, "lead_l1": l1, "t_aud": None if aud is None else 1.0, "avoided": avoided}


def test_gate_five_episodes():
    rows = [mk(f"e{i}") for i in range(4)] + [mk("e4", aud=1.0, l1=1.9)]
    s = si.gate_summary(rows, have_pass2=False)
    p = s["pooled"]
    assert p["n"] == 5 and p["G1"]["k"] == 4 and p["G2"]["k"] == 4 and p["G3"] == "pending"
    assert s["gate"] == {"G1": True, "G2": True, "G3": "pending", "pass": "pending"}
    assert 0.0 < p["G1"]["ci95"][0] < 0.8 < p["G1"]["ci95"][1] < 1.0
    assert abs(p["lead_aud"]["median"] - 1.5) < 1e-9

    ok = [dict(r, avoided=(i < 4)) for i, r in enumerate(rows)]      # 4 / 5 avoided
    assert si.gate_summary(ok, True)["gate"]["pass"] is True
    low = [dict(r, avoided=(i < 3)) for i, r in enumerate(rows)]     # 3 / 5 = 0.6 < 0.7
    assert si.gate_summary(low, True)["gate"] == {"G1": True, "G2": True, "G3": False, "pass": False}

    bad = rows[:3] + [mk("x", aud=None, l1=None), mk("y", aud=0.5)]   # G1 = 3 / 5 = 0.6
    assert si.gate_summary(bad, False)["gate"]["pass"] is False


def test_gate_exclusions_and_families():
    rows = [mk("a"), mk("b", fam="PED"), mk("c", valid=False), mk("d", collision=False), mk("e", warnable=False)]
    s = si.gate_summary(rows, False)
    assert s["excluded"] == {"invalid": 1, "no_collision": 1, "not_warnable": 1, "no_run_in_gate": 0}
    assert s["pooled"]["n"] == 2 and s["families"]["LBRAKE"]["n"] == 1 and s["families"]["PED"]["n"] == 1


def test_schedule_is_t_aud_plus_1p2():
    rows = [dict(mk("a"), t_aud=4.5), dict(mk("b", aud=None), t_aud=None)]
    assert si.schedule(rows) == {"a": {"t_brake_s": 5.7, "brake": 1.0}}


def test_apply_pass2():
    rows = [dict(mk("a"), t_aud=1.0), dict(mk("b"), t_aud=1.0), dict(mk("c", aud=None), t_aud=None), dict(mk("d"), t_aud=1.0)]
    si.apply_pass2(rows, {"a": {"braked": True, "collision": False}, "b": {"braked": True, "collision": True},
                          "c": {"braked": False, "collision": False}})
    assert [r["avoided"] for r in rows] == [True, False, False, None]


def test_parity():
    def r(ep, fam, t):
        return {"episode": ep, "family": fam, "t_aud": t}
    pc = [r("a", "LBRAKE", 4.0), r("b", "LBRAKE", 3.0), r("c", "PED", 2.0), r("d", "PED", None)]
    ph = [r("a", "LBRAKE", 4.2), r("b", "LBRAKE", 3.3), r("c", "PED", 2.0), r("d", "PED", None)]
    p = si.parity(ph, pc)
    assert p["warned_both"] == 3 and p["within_0p3s"] == 3 and p["pass"] is True
    ph2 = [r("a", "LBRAKE", 4.5), r("b", "LBRAKE", 3.0), r("c", "PED", 2.0), r("d", "PED", None)]
    p2 = si.parity(ph2, pc)
    assert abs(p2["share_within"] - 2 / 3) < 1e-9 and p2["pass"] is False
    ph3 = [r("a", "LBRAKE", None), r("b", "LBRAKE", None), r("c", "PED", 2.0), r("d", "PED", None)]   # warned count differs by 2
    p3 = si.parity(ph3, pc)
    assert p3["family_warned_counts"]["LBRAKE"]["diff"] == -2 and p3["pass"] is False


def test_wilson():
    assert si.wilson(0, 0) is None
    lo, hi = si.wilson(5, 5)
    assert hi > 0.999 and 0.5 < lo < 0.6


def test_find_runs_accepts_replay_variant_prefix(tmp_path):
    d = tmp_path / "base_T_capxaxxep000"
    d.mkdir()
    (d / "tracks.csv").write_text("video_ms\n", encoding="utf-8")
    found = si.find_runs(tmp_path, "pc", ["cap_a__ep000"])
    assert found == {"cap_a__ep000": d}
    s = tmp_path / "sup"
    d2 = s / "base_T_capxaxxep001_S12m2"
    d2.mkdir(parents=True)
    (d2 / "tracks.csv").write_text("video_ms\n", encoding="utf-8")
    assert si.find_runs(s, "pc", ["cap_a__ep001"]) == {"cap_a__ep001": d2}
