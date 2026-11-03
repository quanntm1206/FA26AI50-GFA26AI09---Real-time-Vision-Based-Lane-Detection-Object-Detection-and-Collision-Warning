"""Review round 4 N1/N6: false-alarm onsets of the frozen E4 rule (no gates) under BOTH definitions, same replay code, warm-up 2 s excluded everywhere,
exact Poisson CI95. D_dev: warning frame with GT TTC > 5 s or not closing. D_ho: warning frame with GT TTC >= 3 s or no in-path vehicle.
Pools: dev car-following (v6 + safegap), CARLA FA set v1. Plus A73 v2 labelled onsets (FALSE only and FALSE+UNCLEAR).
  <venv python> fa_two_defs.py --out fa_two_defs_v1.json
"""
import argparse, json, math, os, sys
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_grid as gg  # noqa: E402


def pci(k, minutes):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0; hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return [lo / minutes * 10, hi / minutes * 10]


def pool(runs, gt):
    out = {"dev_def": {"onsets": 0}, "ho_def": {"onsets": 0}, "minutes": 0.0}
    frames = 0
    for ep, fr in runs.items():
        w = gg.replay(fr, None, 0, "lane"); prev = False
        for x in gt[ep]:
            if x["t_s"] < gg.WARM_S:
                continue
            frames += 1; ww = bool(w.get(x["frame_id"]))
            lead_ok = x.get("gt_gap_m") is not None and x.get("lead_speed_mps") is not None
            closing = lead_ok and x["gt_speed_mps"] - x["lead_speed_mps"] > gg.CLOSE_MIN
            t = gg.fa_ttc(x)
            bad_dev = ww and (t > 5 or not closing)
            bad_ho = ww and (t >= 3.0 or not lead_ok)
            if ww and not prev:
                out["dev_def"]["onsets"] += bad_dev; out["ho_def"]["onsets"] += bad_ho
            prev = ww
    m = frames * 0.1 / 60; out["minutes"] = round(m, 2)
    for k in ("dev_def", "ho_def"):
        out[k]["per_10min"] = out[k]["onsets"] / m * 10; out[k]["ci95_per_10min"] = pci(out[k]["onsets"], m)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    g6 = gg.gt_by_ep(f"{gg.CAP}/capture_v6/frames.jsonl"); r6 = gg.runs_by_ep(f"{gg.CAP}/pipeline_runs_v6_full/*", g6)
    gs = gg.gt_by_ep("/mnt/c/safegap_carla/capture_v2/frames.jsonl"); rs = gg.runs_by_ep(f"{gg.H}/khang_proto_v1/carla_safegap_outputs/*_carla", gs, exclude="_fps0")
    gf = gg.gt_by_ep(f"{gg.CAP}/capture_fa_v1/frames.jsonl"); rf = gg.runs_by_ep(f"{gg.H}/fa_v1_outputs/*_fa1", gf)
    lab = json.load(open("/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/labels_v2.json"))["totals"]
    res = {"schema": "fcw-fa-two-definitions-v1", "rule": "E4/3.5 s/2, lead lane, replay of runtime fcw_scale (a85005b), warm-up 2 s excluded",
           "dev_car_following": pool({**r6, **rs}, {**g6, **gs}), "carla_fa_v1": pool(rf, gf),
           "a73_v2": {"minutes": lab["minutes"], "false": lab["FALSE"], "false_ci95_per_10min": pci(lab["FALSE"], lab["minutes"]),
                      "false_plus_unclear": lab["FALSE"] + lab["UNCLEAR"], "fpu_ci95_per_10min": pci(lab["FALSE"] + lab["UNCLEAR"], lab["minutes"])}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
