"""amendment 75: one score table for OURS and the 5 open-source systems x tier x dataset (app_fps_protocol_v1 amendment_75), from the outputs
of run_tierb.py / run_tiera.py / op_tierb.py / c2k_score.py / bench_runtime.py and the owner labels (original + blind new labels).

A73: compare_score.per_segment / summary (false level>=1 and audible per hour, pessimistic = unlabelled counted invalid and optimistic =
neutral, valid threats caught, PPV) and paired segment bootstrap of OURS - system (10000, seed 75) with the 74 claims rule (both countings).
CARLA: from imm_rows.csv: warnable valid collisions of LBRAKE / REVEAL / CUTIN (and PED separately): share warned before impact, median lead
time (no warning = 0 s), share with level 1 >= 2.0 s (G2) and audible >= 1.2 s (G1); NHTSA via a71_score.score. KITTI: kitti_replay_score
metrics. comma2k19: c2k_score json. Runtime: bench_runtime json.

  python scripts/ext75/score_all.py --labels-new /mnt/e/week_runs/label_a75/labels_a75_full.csv --out /mnt/e/week_runs/a75/score.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "phone"))
sys.path.insert(0, str(HERE.parents[1] / "carla"))
import a71_score  # noqa: E402
import compare_score as cs  # noqa: E402
import loso_eval as le  # noqa: E402
import stats_s0_s12 as st  # noqa: E402
import tier_eval as te  # noqa: E402

E, F = Path("/mnt/e/week_runs"), Path("/mnt/f/a75_runs")
A = E / "a75"
CARLA_OURS = [E / "a66/pc66b/scores_p2/imm_rows.csv", Path("/mnt/f/a71_pc/scores/imm_rows.csv")]
FAMS = ("LBRAKE", "REVEAL", "CUTIN")


FILLED = F / "_filled"          # addendum 75a: A73 onsets on gap-filled lead rows for every system


def systems() -> list[dict]:
    s = [{"id": "OURS", "tier": "shipped", "a73": FILLED / "OURS", "carla": CARLA_OURS, "kitti": A / "OURS_PC/kitti_score.json",
          "c2k": A / "OURS_PC_c2k_score.json"}]
    for sid in ("OURS_PC", "LYNE", "VCA", "SDI"):
        s.append({"id": f"{sid}", "tier": "B", "a73": FILLED / sid, "carla": [A / sid / "carla/scores/imm_rows.csv"],
                  "kitti": A / sid / "kitti_score.json", "c2k": A / f"{sid}_c2k_score.json"})
    for sid in ("OP", "FP"):
        s.append({"id": sid, "tier": "B", "a73": FILLED / sid, "carla": [], "kitti": None, "c2k": A / f"{sid}_c2k_score.json"})
    for sid in ("VCA", "LYNE", "OADAS"):
        s.append({"id": f"{sid}_A", "tier": "A", "a73": FILLED / f"{sid}_A", "carla": [A / f"{sid}_A/carla/scores/imm_rows.csv"],
                  "kitti": A / f"{sid}_A/kitti_score.json", "c2k": A / f"{sid}_A_c2k_score.json"})
    for arm in ("OURS", "NAIVE"):                 # amendment 74 phone runs (6 segments, fan)
        s.append({"id": f"PHONE_{arm}", "tier": "phone74", "a73": FILLED / f"PHONE_{arm}", "carla": [], "kitti": None, "c2k": None})
    # addendum 75c: Lyne-ADAS L1 pipeline on the A73 (same 6 segments as PHONE_*)
    s.append({"id": "LYNE_PHONE", "tier": "phone75c", "a73": FILLED / "LYNE_PHONE", "carla": [], "kitti": None, "c2k": None})
    return s


def new_labels(export: Path, private: Path, out_csv: Path) -> tuple[Path | None, dict]:
    """Owner export of the blind page + private cluster map -> labels csv (segment, t_s, label, threat_developed) and per-system label shares
    over the labelled clusters (addendum 75b). Returns (csv path or None, {system: {"n", "invalid", "valid", "unsure", "clusters": [...] }})."""
    pairs = [(export, private)] + [(export.parent.with_name(export.parent.name + f"_{b}") / "labels.csv",   # supplementary batches 2, 3
                                    private.with_name(private.stem + f"_{b}" + private.suffix)) for b in ("b2", "b3")]
    labs, maps = [], []
    for e, p in pairs:
        if e.is_file() and p.is_file():
            labs.append(pd.read_csv(e, dtype=str, keep_default_na=False))
            maps.append(pd.read_csv(p, dtype=str, keep_default_na=False))
    if not labs:
        return None, {}
    lab, mp = pd.concat(labs, ignore_index=True), pd.concat(maps, ignore_index=True)
    if "nuisance" not in lab.columns:
        lab["nuisance"] = ""
    m = mp.merge(lab[["onset_id", "label", "threat_developed", "nuisance"]], on="onset_id")
    m = m[m.label.str.strip().str.lower().isin(["valid", "invalid", "unsure"])]
    m[["segment", "t_s", "label", "threat_developed"]].to_csv(out_csv, index=False)
    shares: dict = {}
    for r in m.itertuples():
        lb = r.label.strip().lower()
        # addendum 75d: nuisance only counts on valid + threat n
        nuis = lb == "valid" and r.threat_developed.strip().lower() == "n" and r.nuisance.strip().lower() == "f"
        for s in r.systems.split(";"):
            d = shares.setdefault(s, {"n": 0, "invalid": 0, "valid": 0, "unsure": 0, "nuisance": 0, "labels": []})
            d["n"] += 1
            d[lb] += 1
            d["nuisance"] += int(nuis)
            d["labels"].append(lb)
    return out_csv, shares


def secondary_75d(d: Path, lab_lvl, sh: dict | None, hours: float) -> dict:
    """addendum 75d: strict PPV = valid threat / all labelled onsets (neutral in the denominator) and nuisance / h = flagged onsets of the
    labelled new clusters + still-unlabelled onsets x the system's nuisance share (ratio estimate as 75b)."""
    cls = le.classify(le.load_point(d), lab_lvl)
    n = sum(c["n"] for c in cls.values())
    unl = sum(len(c["unlabelled"]) for c in cls.values())
    inv_lab = sum(c["invalid"] for c in cls.values()) - unl
    neu = sum(c["neutral"] for c in cls.values())
    val = n - inv_lab - unl - neu
    lab = n - unl
    out = {"labelled_onsets": lab, "unlabelled_onsets": unl, "valid_threat": val, "neutral": neu, "invalid": inv_lab,
           "strict_ppv": {"value": round(val / lab, 3) if lab else None, "wilson95": st.wilson(val, lab)}}
    if sh and sh["n"]:
        p = sh["nuisance"] / sh["n"]
        out["nuisance"] = {"labelled_new_clusters": sh["n"], "flagged": sh["nuisance"], "share": round(p, 3),
                           "per_h_est": round((sh["nuisance"] + unl * p) / hours, 2) if hours else None}
    return out


def estimated(seg: dict[str, dict], p_inv: float) -> dict[str, dict]:
    """addendum 75b: invalid_est = invalid_opt + (invalid_pess - invalid_opt) * p_inv per segment (still-unlabelled onsets at the sample share)."""
    out = {}
    for s, v in seg.items():
        w = dict(v)
        for k in ("l1", "aud"):
            w[f"{k}_invalid_est"] = v[f"{k}_invalid_opt"] + (v[f"{k}_invalid"] - v[f"{k}_invalid_opt"]) * p_inv
        out[s] = w
    return out


def paired_est(a: dict, b: dict, la: list[str], lb_: list[str], n: int = 2000, seed: int = 75) -> dict:
    """OURS(a) - system(b) of the estimated false / h, bootstrap over segments and over each system's labelled-cluster labels."""
    segs = sorted(set(a) & set(b))
    h = np.array([a[s]["hours"] for s in segs])
    rng = np.random.default_rng(seed)
    out = {}
    for k in ("l1", "aud"):
        def arr(d, key):
            return np.array([d[s][key] for s in segs], float)
        ao, ap, bo, bp = arr(a, f"{k}_invalid_opt"), arr(a, f"{k}_invalid"), arr(b, f"{k}_invalid_opt"), arr(b, f"{k}_invalid")
        diffs = []
        for _ in range(n):
            i = rng.integers(0, len(segs), len(segs))
            pa = np.mean(rng.choice(la, len(la)) == "invalid") if la else 1.0
            pb = np.mean(rng.choice(lb_, len(lb_)) == "invalid") if lb_ else 1.0
            ea = (ao[i] + (ap[i] - ao[i]) * pa).sum() / h[i].sum()
            eb = (bo[i] + (bp[i] - bo[i]) * pb).sum() / h[i].sum()
            diffs.append(ea - eb)
        out[f"{k}_est_diff_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        ci = out[f"{k}_est_diff_ci95"]
        out[f"{k}_claim"] = "OURS fewer false" if ci[1] < 0 else "OURS more false" if ci[0] > 0 else "no measurable difference"
    return out


def carla_metrics(paths: list[Path]) -> dict | None:
    frames = [pd.read_csv(p) for p in paths if p.is_file()]
    if not frames:
        return None
    rows = pd.concat(frames)
    out = {}
    el = rows[(rows.valid == True) & (rows.warnable == True) & (rows.collision == True)]   # noqa: E712
    for name, g in (("imminent_LBRAKE_REVEAL_CUTIN", el[el.family.isin(FAMS)]), ("PED", el[el.family == "PED"])):
        if len(g) == 0:
            continue
        l1 = pd.to_numeric(g.lead_l1, errors="coerce").fillna(0.0).clip(lower=0)
        au = pd.to_numeric(g.lead_aud, errors="coerce").fillna(0.0).clip(lower=0)
        out[name] = {"n": int(len(g)), "warned_l1": round(float((l1 > 0).mean()), 3), "warned_aud": round(float((au > 0).mean()), 3),
                     "median_lead_l1_s": round(float(l1.median()), 2), "median_lead_aud_s": round(float(au.median()), 2),
                     "G2_l1_ge_2s": round(float((l1 >= 2.0).mean()), 3), "G1_aud_ge_1p2s": round(float((au >= 1.2).mean()), 3)}
    nh = rows[rows.episode.str.startswith("cap_nhtsa_fcw_v1__")]
    if len(nh):
        r = a71_score.score(nh)
        out["NHTSA"] = {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("audible_pass", "trials", "level1_pass_descriptive", "pass")})
                        for k, v in r.items()}
    return out


def kitti_metrics(p: Path | None) -> dict | None:
    if p is None or not p.is_file():
        return None
    v = next(iter(json.loads(p.read_text(encoding="utf-8"))["variants"].values()))["metrics"]
    r = lambda x, n: None if x is None else round(float(x), n)     # noqa: E731  (tier-A systems have no TTC output)
    return {"range_abs_rel": r(v["distance"].get("abs_rel"), 3), "range_delta10": r(v["distance"].get("delta10"), 3),
            "ttc_median_abs_s": r(v["ttc"].get("median_abs_s"), 2), "fcw_precision": r(v["fcw"].get("precision"), 3),
            "fcw_recall": r(v["fcw"].get("recall"), 3), "false_per_min": r(v["fcw"].get("false_warnings_per_min"), 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--label-export", type=Path, default=Path("/mnt/c/a75_label/labels.csv"), help="owner export of the blind page")
    ap.add_argument("--label-map", type=Path, default=A / "label_map_private.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    new_csv, shares = new_labels(a.label_export, a.label_map, A / "labels_a75_new.csv")
    paths = list(st.LABELS) + ([new_csv] if new_csv else [])
    lab_lvl = le.load_labels(paths)
    lab_t = te.attach_tiers(te.load_label_table(paths), te.load_tiers(st.TIERS))
    res = {"labels": [str(p) for p in paths], "new_label_shares": {k: {kk: vv for kk, vv in v.items() if kk != "labels"} for k, v in shares.items()},
           "systems": {}}
    seg = {}
    for s in systems():
        r: dict = {"tier": s["tier"]}
        if s["a73"].is_dir() and any(s["a73"].iterdir()):
            seg[s["id"]] = cs.per_segment(s["a73"], lab_lvl, lab_t)
            r["a73"] = cs.summary(seg[s["id"]])
            sh = shares.get(s["id"])
            p_inv = sh["invalid"] / sh["n"] if sh and sh["n"] else None
            if p_inv is not None:                    # addendum 75b estimate of the still-unlabelled onsets
                est = estimated(seg[s["id"]], p_inv)
                h = sum(v["hours"] for v in est.values())
                r["a73"]["p_invalid_new_sample"] = {"p": round(p_inv, 3), "n_labelled_clusters": sh["n"]}
                for k in ("l1", "aud"):
                    r["a73"][f"{k}_false_per_h_est"] = round(sum(v[f"{k}_invalid_est"] for v in est.values()) / h, 2)
            r["a73"]["secondary_75d"] = secondary_75d(s["a73"], lab_lvl, sh, r["a73"]["hours"])
        r["carla"] = carla_metrics(s["carla"])
        r["kitti"] = kitti_metrics(s["kitti"])
        if s.get("c2k") is not None and s["c2k"].is_file():
            r["c2k"] = json.loads(s["c2k"].read_text(encoding="utf-8"))
        res["systems"][s["id"]] = r
    if "OURS" in seg:
        res["paired_OURS_minus"] = {k: cs.paired(seg["OURS"], v, seed=75) for k, v in seg.items() if k != "OURS"}
        if shares:
            res["paired_OURS_minus_est"] = {k: paired_est(seg["OURS"], v, shares.get("OURS", {}).get("labels", []),
                                                          shares.get(k, {}).get("labels", [])) for k, v in seg.items() if k not in ("OURS",)}
    if "PHONE_OURS" in seg:                           # same-device comparison on the 6 phone segments (74 + 75c)
        res["paired_PHONE_OURS_minus"] = {k: cs.paired(seg["PHONE_OURS"], seg[k], seed=75) for k in ("PHONE_NAIVE", "LYNE_PHONE") if k in seg}
    if "OURS_PC" in seg:
        res["paired_OURS_PC_minus_tierB"] = {k: cs.paired(seg["OURS_PC"], v, seed=75) for k, v in seg.items()
                                             if k in ("LYNE", "VCA", "SDI", "OP", "FP")}
    rt = A / "runtime.json"
    if rt.is_file():
        res["runtime_pc_gpu"] = json.loads(rt.read_text(encoding="utf-8"))
    a.out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("tier",)} | {"a73_l1_pess": (v.get("a73") or {}).get("l1_false_per_h_pess")}
                      for k, v in res["systems"].items()}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
