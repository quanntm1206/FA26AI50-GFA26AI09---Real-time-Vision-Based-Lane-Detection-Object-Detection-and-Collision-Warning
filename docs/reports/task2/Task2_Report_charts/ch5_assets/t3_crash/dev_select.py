"""crash_closed_loop_v1 step 5: rule selection on DEV (protocol rule_selection_on_dev).
Avoidance on the dev crash sets is PREDICTED (crash_predict, brake 1.0 calibration); the selected rule is then confirmed with a real pass 2.
FA pools (definition: urgent onset with GT TTC >= 4 s, no in-path object, or not closing; first 2 s excluded); A73: every onset counted.
  <venv python> dev_select.py --out dev_select_v1.json
"""
import argparse, glob, itertools, json, math, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warn_times as wt  # noqa: E402
import crash_predict as cp  # noqa: E402

CAP = "/mnt/e/FA26AI71_Quan/carla_captures"; H = os.path.expanduser("~"); D = "/mnt/d/FA26AI71_crash"
CAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "brake_calib_v1.json")))["a_curve_mps2"]
REAR = ("CCRs", "CCRm", "CCRb", "MOTO", "MOTOm", "MOTOb")


def runs_by_ep(pattern, exclude=None):
    out = {}
    for d in sorted(glob.glob(pattern)):
        if exclude and exclude in d:
            continue
        p = wt.find(d, "track_frames")
        if p:
            out[wt.jl(p)[0]["frame_id"].rsplit("_", 1)[0]] = d
    return out


def gt_rows(path):
    g = defaultdict(list)
    for r in wt.jl(path):
        g[r["episode"]].append(r)
    return {k: sorted(v, key=lambda r: r["t_s"]) for k, v in g.items()}


def baseline_crash(rows, rep):
    return bool(rep.get("collision")) or (rep.get("min_gap_m") is not None and rep["min_gap_m"] <= 0.5)


def crash_eval(cands_cache, cand, sets):
    per = []
    for cap, runs, rep in sets:
        g = gt_rows(f"{cap}/frames.jsonl")
        for ep, rows in g.items():
            if ep not in runs or not baseline_crash(rows, rep[ep]):
                continue
            key = (runs[ep],) + cand
            if key not in cands_cache:
                cands_cache[key] = wt.warnings(runs[ep], cand[0], cand[1], cand[2])
            w = cands_cache[key]
            tw = next((r["t_s"] for r in rows if r["t_s"] >= wt.WARM_S and w.get(r["frame_id"])), None)
            scen = rows[0]["scenario"]; v = rows[0]["ego_kmh_target"]
            if tw is None:
                per.append({"episode": ep, "scenario": scen, "ego_kmh": v, "warned": False, "avoided": False}); continue
            pr = cp.predict(rows, tw + wt.REACTION_S, CAL["1.0"])
            per.append({"episode": ep, "scenario": scen, "ego_kmh": v, "warned": True, "t_warn_s": tw,
                        "avoided": pr.get("predictable") and not pr.get("pred_collision"), "pred_min_gap_m": pr.get("pred_min_gap_m")})
    rear = [p for p in per if p["scenario"] in REAR and p["ego_kmh"] <= 50]
    return per, (sum(p["avoided"] for p in per) / len(per) if per else None), (sum(p["avoided"] for p in rear) / len(rear) if rear else None)


def fa_pool(cache, cand, runs, gt):
    frames = ons = 0
    for ep, d in runs.items():
        if gt is not None and ep not in gt:
            continue
        key = (d,) + cand
        if key not in cache:
            cache[key] = wt.warnings(d, cand[0], cand[1], cand[2])
        w = cache[key]; prev = False
        if gt is None:
            fr = wt.jl(wt.find(d, "fcw_frames") or wt.find(d, "track_frames"))
            for r in fr:
                frames += 1; ww = bool(w.get(r["frame_id"])); ons += ww and not prev; prev = ww
            continue
        for x in gt[ep]:
            if x["t_s"] < wt.WARM_S:
                continue
            frames += 1; ww = bool(w.get(x["frame_id"]))
            lead_ok = x.get("gt_gap_m") is not None and x.get("lead_speed_mps") is not None
            closing = lead_ok and x["gt_speed_mps"] - x["lead_speed_mps"] > 0.3
            if ww and not prev and (not lead_ok or not closing or wt.gt_ttc(x) >= 4.0):
                ons += 1
            prev = ww
    m = frames * 0.1 / 60
    return {"minutes": round(m, 2), "onsets": ons, "per_10min": ons / m * 10 if m else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    sets = []
    for name in ("crash_dev_highway_v1", "crash_dev_ped_v1"):
        cap = f"{D}/{name}_p1"
        rep = {e["name"]: e for e in json.load(open(f"{cap}/capture_report.json"))["episodes"]}
        sets.append((cap, runs_by_ep(f"{H}/crash_outputs/dev_{name.split('_')[2]}/*"), rep))
    g6 = gt_rows(f"{CAP}/capture_v6/frames.jsonl"); gs = gt_rows("/mnt/c/safegap_carla/capture_v2/frames.jsonl"); gf = gt_rows(f"{CAP}/capture_fa_v1/frames.jsonl")
    pools = {"carfollow": ({**runs_by_ep(f"{CAP}/pipeline_runs_v6_full/*"), **runs_by_ep(f"{H}/khang_proto_v1/carla_safegap_outputs/*_carla", exclude="_fps0")}, {**g6, **gs}),
             "carla_fa_v1": (runs_by_ep(f"{H}/fa_v1_outputs/*_fa1"), gf),
             "a73_v1": (runs_by_ep(f"{H}/fcwa73_outputs/*_fcwa73"), None), "a73_v2": (runs_by_ep(f"{H}/fcwa73v2_outputs/*_fcwa73v2"), None)}
    cache, grid = {}, []
    for cand in itertools.product([3.0, 3.5], [None, 30.0], [False, True]):
        per, av_all, av_rear = crash_eval(cache, cand, sets)
        fa = {k: fa_pool(cache, cand, r, g) for k, (r, g) in pools.items()}
        ok = all(v["per_10min"] is not None and v["per_10min"] <= 1.0 for v in fa.values())
        row = {"thr": cand[0], "R": cand[1], "strict": cand[2], "avoid_all": av_all, "avoid_rear_le50": av_rear, "n_crash": len(per), "fa": fa, "fa_ok": ok, "per": per}
        grid.append(row); print(cand, round(av_all or 0, 3), round(av_rear or 0, 3), {k: round(v["per_10min"], 2) for k, v in fa.items()}, ok, flush=True)
    ok = [g for g in grid if g["fa_ok"]]
    tot = lambda g: sum(v["onsets"] for v in g["fa"].values())
    if ok:
        sel, how = max(ok, key=lambda g: (g["avoid_all"], -tot(g))), "criterion"
    else:
        fb = [g for g in grid if (g["avoid_rear_le50"] or 0) >= 0.8]
        sel, how = (min(fb, key=lambda g: max(v["per_10min"] for v in g["fa"].values())) if fb else None), "fallback"
    json.dump({"schema": "crash-dev-select-v1", "grid": grid, "selected": sel and {k: sel[k] for k in ("thr", "R", "strict")}, "selected_by": how},
              open(a.out, "w"), indent=1)
    print("SELECTED", sel and {k: sel[k] for k in ("thr", "R", "strict", "avoid_all", "avoid_rear_le50")}, how)


if __name__ == "__main__":
    main()
