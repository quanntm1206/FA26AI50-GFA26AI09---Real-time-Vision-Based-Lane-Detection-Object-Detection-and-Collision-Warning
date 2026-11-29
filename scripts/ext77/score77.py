"""amendment 77 scoring: two-tier warning (visual = OURS OR shadow NAIVE, audible = AND rules) on the 11 A73 evaluation segments
(app_fps_protocol_v1 amendment_77). One OURS phone run per segment; N* (naive_shadow) on its lead rows; no second run is merged.

  python scripts/ext77/score77.py --out E:/week_runs/a77

Visual: lead level = max(OURS, N*), ttc_s of the row = the TTC of the arm with the higher level (OURS on ties); onsets / labels exactly
compare_score.per_segment (loso_eval). Audible: sound rule of AlertTiers (addendum_b: condition held >= 0.5 s, ego speed > 15 km/h,
>= 3 s since the previous sound, one sound per condition episode) on A_cur (OURS level 2) and the AND grid; matching as tier_eval
(latest label in [t - 6, t + 1]); LOSO choice and gates as registered.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "phone"))
import compare_score as cs  # noqa: E402
import loso_eval as le  # noqa: E402
import naive_shadow as ns  # noqa: E402
import tier_eval as te  # noqa: E402

SEGS = ["20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
        "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"]
# T_<seg>/tracks.csv + metrics.csv of the phone OURS runs; E:/week_runs/a73/runs_identity holds WSL symlinks to these same files
RAW = Path("E:/week_runs/tier2/T")
FILLED = Path("F:/a75_runs/_filled/OURS")                       # base_T_<seg>_S12m2/tracks.csv (official OURS levels)
GPS = Path("E:/A73_raw/drive_20261004/raw/Documents/LaneTeach")  # <seg>/gps.csv
REPO = HERE.parents[2]
LABELS = [Path("E:/week_runs/label_t11/label_F.csv"), Path("E:/week_runs/label_a59/labels.csv"),
          REPO / "docs/reports/final_RP_data/a75_labels/labels_a75_new.reviewed_b3.csv"]
TIERS = Path("E:/week_runs/label_tier/labels.csv")
PUBLISHED = Path("E:/week_runs/a75/score_reviewed_b3.json")

HOLD_S, MIN_SPEED_MPS, GAP_S = 0.5, 15.0 / 3.6, 3.0
GRID = [("AND1", 0.5), ("AND1", 2.0), ("AND2", 0.5), ("AND2", 2.0)]
RULES = ["A_cur"] + [f"{k}_{w}" for k, w in GRID]
LOST_W = 10.0
SEED, NBOOT = 77, 10000


# ------------------------------------------------------------------ inputs
def lead_frames(seg: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(filled OURS tracks with naive columns on lead rows, per-video_ms lead frame table for the sound rules)."""
    raw = pd.read_csv(RAW / f"T_{seg}" / "tracks.csv")
    met = pd.read_csv(RAW / f"T_{seg}" / "metrics.csv", low_memory=False)
    sh = ns.shadow(raw, metrics=met)[["video_ms", "track_id", "naive_ttc_s", "naive_level"]]
    sh = sh.drop_duplicates(["video_ms", "track_id"], keep="last")
    tr = pd.read_csv(FILLED / f"base_T_{seg}_S12m2" / "tracks.csv")
    tr["_row"] = np.arange(len(tr))
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce") == 1]
    j = lead[["_row", "video_ms", "track_id"]].merge(sh, on=["video_ms", "track_id"], how="left")
    tr["naive_level"] = 0
    tr["naive_ttc_s"] = np.nan
    tr.loc[j["_row"].to_numpy(), "naive_level"] = j["naive_level"].fillna(0).astype(int).to_numpy()
    tr.loc[j["_row"].to_numpy(), "naive_ttc_s"] = j["naive_ttc_s"].to_numpy()
    coverage = {"lead_rows": int(len(lead)), "with_shadow_row": int(j["naive_level"].notna().sum()),
                "raw_lead_rows": int((pd.to_numeric(raw["is_lead"], errors="coerce") == 1).sum())}
    tr.attrs["frames_ms"] = np.unique(pd.to_numeric(met["video_ms"], errors="coerce").dropna().to_numpy(float))
    return tr, coverage


def gps_speed(seg: str):
    g = pd.read_csv(GPS / seg / "gps.csv").dropna(subset=["video_ms", "speed_mps"]).sort_values("video_ms")
    x, y = g["video_ms"].to_numpy(float), g["speed_mps"].to_numpy(float)
    return lambda ms: np.interp(ms, x, y)


def frame_table(tr: pd.DataFrame) -> pd.DataFrame:
    """addendum 77b: one row per PROCESSED frame of the raw run (metrics.csv video_ms); the max-level real lead row of that frame
    (rows inserted by the 75a fill have no track_id and are ignored), level 0 / no N* when the frame has no lead row."""
    real = tr[pd.to_numeric(tr["track_id"], errors="coerce").notna()]
    lead = real[pd.to_numeric(real["is_lead"], errors="coerce").fillna(0) == 1].copy()
    for c in ("video_ms", "ttc_s", "range_m", "v2m_m", "naive_ttc_s"):
        lead[c] = pd.to_numeric(lead[c], errors="coerce")
    lead["level"] = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int)
    lead = lead.dropna(subset=["video_ms"]).sort_values(["video_ms", "level"], ascending=[True, False], kind="stable")
    lead = lead.drop_duplicates("video_ms")
    frames = pd.DataFrame({"video_ms": tr.attrs["frames_ms"]})
    ft = frames.merge(lead[["video_ms", "level", "ttc_s", "range_m", "v2m_m", "naive_level"]], on="video_ms", how="left")
    ft["level"] = ft["level"].fillna(0).astype(int)
    ft["naive_level"] = ft["naive_level"].fillna(0).astype(int)
    return ft


# ------------------------------------------------------------------ visual tier
def visual_or(tr: pd.DataFrame, zero_naive: bool = False) -> pd.DataFrame:
    out = tr.copy()
    is_lead = pd.to_numeric(out["is_lead"], errors="coerce").fillna(0) == 1
    lo = pd.to_numeric(out["level"], errors="coerce").fillna(0).astype(int)
    ln = out["naive_level"].astype(int) * (0 if zero_naive else 1)
    use_n = is_lead & (ln > lo)
    out["level"] = np.where(is_lead, np.maximum(lo, ln), lo)
    out["ttc_s"] = np.where(use_n, out["naive_ttc_s"], pd.to_numeric(out["ttc_s"], errors="coerce"))
    return out


def write_view(frames: dict[str, pd.DataFrame], d: Path) -> Path:
    for seg, t in frames.items():
        p = d / f"T_{seg}"
        p.mkdir(parents=True, exist_ok=True)
        t[["t_ns", "video_ms", "track_id", "cls", "range_m", "v2m_m", "ttc_s", "level", "is_lead"]].to_csv(p / "tracks.csv", index=False)
    return d


def first_ttc(d: Path, lab_lvl) -> dict[str, dict]:
    cls = le.classify(le.load_point(d), lab_lvl)
    return {s: c["valid"] for s, c in cls.items()}


def visual_gate(o: dict, v: dict, ttc_o: list[float], ttc_v: list[float]) -> dict:
    thr_o = sum(len(x["valid_set"]) for x in o.values())
    thr_v = sum(len(x["valid_set"]) for x in v.values())
    res = {"threats_OURS": thr_o, "threats_V_OR": thr_v}
    c1 = {}
    for mode, key in (("pess", "l1_invalid"), ("opt", "l1_invalid_opt")):
        inv_o, inv_v = sum(x[key] for x in o.values()), sum(x[key] for x in v.values())
        sc = LOST_W * (thr_v - thr_o) - (inv_v - inv_o)
        c1[mode] = {"invalid_OURS": inv_o, "invalid_V_OR": inv_v, "score": sc, "pass": sc > 0}
    p = cs.paired(v, o, n=NBOOT, seed=SEED)
    med_o = float(np.median(ttc_o)) if ttc_o else None
    med_v = float(np.median(ttc_v)) if ttc_v else None
    res.update({"c1_score": c1, "c2_threats_diff_boot": p["valid_caught_diff"], "paired_V_minus_OURS": p,
                "c3_median_ttc": {"OURS": med_o, "V_OR": med_v, "pass": med_o is not None and med_v is not None and med_v >= med_o - 0.3}})
    res["pass"] = bool(c1["pess"]["pass"] and c1["opt"]["pass"] and p["valid_caught_diff"]["ci95"][0] > 0 and res["c3_median_ttc"]["pass"])
    return res


# ------------------------------------------------------------------ audible tier
def sounds(ft: pd.DataFrame, speed, rule: str) -> list[dict]:
    """AlertTiers sound rule on a per-frame condition; one sound per condition episode."""
    t = ft["video_ms"].to_numpy(float) / 1000.0
    lo, ln = ft["level"].to_numpy(int), ft["naive_level"].to_numpy(int)
    if rule == "A_cur":
        cond_o, w = lo == 2, None
    else:
        kind, w = rule.split("_")[0], float(rule.split("_")[1])
        cond_o = lo >= 1 if kind == "AND1" else lo == 2
    v = speed(ft["video_ms"].to_numpy(float))
    out, since, sounded, last, last_n1, prev = [], None, False, -math.inf, -math.inf, False
    for i in range(len(t)):
        if ln[i] >= 1:
            last_n1 = t[i]
        c = bool(cond_o[i]) and (w is None or t[i] - last_n1 <= w + 1e-9)
        if c and not prev:
            since, sounded = t[i], False
        if not c:
            since = None
        if (c and since is not None and not sounded and t[i] - since >= HOLD_S - 1e-9 and v[i] > MIN_SPEED_MPS
                and t[i] - last >= GAP_S):
            sounded, last = True, t[i]
            out.append({"t": float(t[i]), "ttc": float(ft["ttc_s"].iloc[i]), "range_m": float(ft["range_m"].iloc[i]),
                        "v2m_m": float(ft["v2m_m"].iloc[i])})
        prev = c
    return out


def score_sounds(snd: list[dict], seg_labels: pd.DataFrame) -> dict:
    lt = seg_labels["t_s"].to_numpy(float)
    kind = seg_labels["kind"].to_numpy(object)
    tier = seg_labels["tier"].to_numpy(object)
    first: dict[int, float] = {}
    inv = unl = neu = 0
    for o in snd:
        j = te.match_label(o["t"], lt)
        if j < 0:
            unl += 1
            inv += 1
        elif kind[j] == "invalid":
            inv += 1
        elif kind[j] == "valid":
            first.setdefault(j, o["ttc"])
        else:
            neu += 1
    return {"sounds": len(snd), "invalid": inv, "invalid_opt": inv - unl, "unlabelled": unl, "neutral": neu,
            "valid": sorted(first), "ttc_first": {int(j): first[j] for j in first},
            "imm_total": int(np.sum((kind == "valid") & (tier == "imminent"))),
            "imm_caught": sorted(j for j in first if tier[j] == "imminent")}


def pick(res: dict, train: list[str]) -> str:
    def key(ir):
        i, r = ir
        removed = sum(res["A_cur"][s]["invalid"] - res[r][s]["invalid"] for s in train)
        lost = sum(len(set(res["A_cur"][s]["valid"]) - set(res[r][s]["valid"])) for s in train)
        kept = sum(res[r][s]["sounds"] for s in train)
        return (-(removed - LOST_W * lost), lost, -kept, i)
    return min(enumerate(RULES[1:]), key=key)[1]


def agg(parts: list[dict], hours: float) -> dict:
    ttc = [x for p in parts for x in p["ttc_first"].values() if math.isfinite(x)]
    inv, opt = sum(p["invalid"] for p in parts), sum(p["invalid_opt"] for p in parts)
    return {"sounds": sum(p["sounds"] for p in parts), "invalid": inv, "invalid_opt": opt,
            "invalid_per_h_pess": inv / hours, "invalid_per_h_opt": opt / hours, "ci95_pess": list(le.poisson_ci(inv, hours)),
            "unlabelled": sum(p["unlabelled"] for p in parts), "valid_threats": sum(len(p["valid"]) for p in parts),
            "imminent": f"{sum(len(p['imm_caught']) for p in parts)}/{sum(p['imm_total'] for p in parts)}",
            "imminent_caught": sum(len(p["imm_caught"]) for p in parts), "median_ttc_first": float(np.median(ttc)) if ttc else None}


def audible_gate(held: dict, cur: dict) -> dict:
    g = {"c1_pess": held["invalid_per_h_pess"] <= 0.5 * cur["invalid_per_h_pess"],
         "c1_opt": held["invalid_per_h_opt"] <= 0.5 * cur["invalid_per_h_opt"],
         "c2_imminent": held["imminent_caught"] >= cur["imminent_caught"],
         "c3_threats": held["valid_threats"] >= 0.7 * cur["valid_threats"],
         "c4_ttc": (held["median_ttc_first"] is not None and cur["median_ttc_first"] is not None
                    and held["median_ttc_first"] >= cur["median_ttc_first"] - 0.3)}
    g["pass"] = all(g.values())
    return g


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    lab_lvl = le.load_labels(LABELS)
    lab_t = te.attach_tiers(te.load_label_table(LABELS), te.load_tiers(TIERS))
    by_seg = {s: g.reset_index(drop=True) for s, g in lab_t.groupby("segment")}

    trs, cov = {}, {}
    for s in SEGS:
        trs[s], cov[s] = lead_frames(s)
        print(s, cov[s], flush=True)
    res: dict = {"labels": [str(p) for p in LABELS], "coverage": cov}

    # control C2: V_OR with N* = 0 reproduces OURS (and the published score)
    d0 = write_view({s: visual_or(t, zero_naive=True) for s, t in trs.items()}, a.out / "view_zero")
    seg_o = cs.per_segment(FILLED, lab_lvl, lab_t)
    seg_0 = cs.per_segment(d0, lab_lvl, lab_t)
    same = all(seg_o[s]["l1_invalid"] == seg_0[s]["l1_invalid"] and seg_o[s]["valid_set"] == seg_0[s]["valid_set"] for s in SEGS)
    pub = json.loads(PUBLISHED.read_text(encoding="utf-8"))["systems"]["OURS"]["a73"] if PUBLISHED.is_file() else {}
    so = cs.summary(seg_o)
    res["control_C2"] = {"zero_naive_equals_OURS": same, "OURS_l1_false_per_h_pess": so["l1_false_per_h_pess"]["value"],
                         "OURS_threats": so["valid_threats_caught"],
                         "published": {"l1": (pub.get("l1_false_per_h_pess") or {}).get("value"), "threats": pub.get("valid_threats_caught")}}
    print("C2", json.dumps(res["control_C2"]), flush=True)
    if not same or abs(res["control_C2"]["OURS_l1_false_per_h_pess"] - (res["control_C2"]["published"]["l1"] or -1)) > 0.01 \
            or so["valid_threats_caught"] != res["control_C2"]["published"]["threats"]:
        res["stopped"] = "control C2 failed"
        (a.out / "score.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print("C2 FAIL -> stop")
        return 1

    # visual tier
    dv = write_view({s: visual_or(t) for s, t in trs.items()}, a.out / "view_V_OR")
    seg_v = cs.per_segment(dv, lab_lvl, lab_t)
    f_o, f_v = first_ttc(FILLED, lab_lvl), first_ttc(dv, lab_lvl)
    ttc_o = [x for s in f_o for x in f_o[s].values() if math.isfinite(x)]
    ttc_v = [x for s in f_v for x in f_v[s].values() if math.isfinite(x)]
    res["visual"] = {"OURS": so, "V_OR": cs.summary(seg_v), "gate_G_V": visual_gate(seg_o, seg_v, ttc_o, ttc_v)}
    print("G_V", json.dumps(res["visual"]["gate_G_V"], default=str), flush=True)

    # audible tier
    per: dict[str, dict[str, dict]] = {r: {} for r in RULES}
    hours = {}
    pts = le.load_point(FILLED)
    snd_rows = []
    for s in SEGS:
        ft = frame_table(trs[s])
        sp = gps_speed(s)
        hours[s] = pts[s]["dur_s"] / 3600.0
        for r in RULES:
            snd = sounds(ft, sp, r)
            per[r][s] = score_sounds(snd, by_seg[s])
            snd_rows += [{"segment": s, "rule": r, **o} for o in snd]
    pd.DataFrame(snd_rows).to_csv(a.out / "sounds.csv", index=False)
    H = sum(hours.values())
    res["audible_in_sample"] = {r: agg([per[r][s] for s in SEGS], H) for r in RULES}
    chosen = {s: pick(per, [t for t in SEGS if t != s]) for s in SEGS}
    held = agg([per[chosen[s]][s] for s in SEGS], H)
    cur = res["audible_in_sample"]["A_cur"]
    res["audible"] = {"loso_chosen": chosen, "held_out": held, "A_cur": cur, "gate_G_A": audible_gate(held, cur)}
    print("G_A", json.dumps(res["audible"], default=str), flush=True)
    res["verdict"] = {"visual": "PASS" if res["visual"]["gate_G_V"]["pass"] else "FAIL",
                      "audible": "PASS" if res["audible"]["gate_G_A"]["pass"] else "FAIL"}
    (a.out / "score.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (a.out / "loso.json").write_text(json.dumps({"chosen": chosen, "per_rule_segment": per}, indent=1, default=str), encoding="utf-8")
    print("VERDICT", res["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
