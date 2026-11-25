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


def systems() -> list[dict]:
    s = [{"id": "OURS", "tier": "shipped", "a73": E / "a68/replay/B12/m2", "carla": CARLA_OURS, "kitti": A / "OURS_PC/kitti_score.json",
          "c2k": A / "OURS_PC_c2k_score.json"}]
    for sid in ("OURS_PC", "LYNE", "VCA", "SDI"):
        s.append({"id": f"{sid}", "tier": "B", "a73": F / sid / "a73/replay", "carla": [A / sid / "carla/scores/imm_rows.csv"],
                  "kitti": A / sid / "kitti_score.json", "c2k": A / f"{sid}_c2k_score.json"})
    for sid in ("OP", "FP"):
        s.append({"id": sid, "tier": "B", "a73": F / sid / "a73/replay", "carla": [], "kitti": None, "c2k": A / f"{sid}_c2k_score.json"})
    for sid in ("VCA", "LYNE", "OADAS"):
        s.append({"id": f"{sid}_A", "tier": "A", "a73": F / f"{sid}_A/a73/replay", "carla": [A / f"{sid}_A/carla/scores/imm_rows.csv"],
                  "kitti": A / f"{sid}_A/kitti_score.json", "c2k": A / f"{sid}_A_c2k_score.json"})
    return s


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
    ap.add_argument("--labels-new", type=Path, default=None, help="owner labels of the blind new onsets (segment, t_s, label, threat_developed)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    paths = list(st.LABELS) + ([a.labels_new] if a.labels_new and a.labels_new.is_file() else [])
    lab_lvl = le.load_labels(paths)
    lab_t = te.attach_tiers(te.load_label_table(paths), te.load_tiers(st.TIERS))
    res = {"labels": [str(p) for p in paths], "systems": {}}
    seg = {}
    for s in systems():
        r: dict = {"tier": s["tier"]}
        if s["a73"].is_dir() and any(s["a73"].iterdir()):
            seg[s["id"]] = cs.per_segment(s["a73"], lab_lvl, lab_t)
            r["a73"] = cs.summary(seg[s["id"]])
        r["carla"] = carla_metrics(s["carla"])
        r["kitti"] = kitti_metrics(s["kitti"])
        if s.get("c2k") is not None and s["c2k"].is_file():
            r["c2k"] = json.loads(s["c2k"].read_text(encoding="utf-8"))
        res["systems"][s["id"]] = r
    if "OURS" in seg:
        res["paired_OURS_minus"] = {k: cs.paired(seg["OURS"], v, seed=75) for k, v in seg.items() if k != "OURS"}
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
