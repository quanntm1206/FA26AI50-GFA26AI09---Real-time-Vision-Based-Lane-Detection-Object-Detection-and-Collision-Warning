"""crash_closed_loop_v1 TEST false alarms on CARLA FA v2: runtime fcw_frames (selected rule as runtime flags) under the locked definition
(urgent onset with GT TTC >= 4 s, or no in-path object, or not closing; first 2 s excluded); exact Poisson CI95.
Also checks runtime warnings == replay (warn_times.warnings with thr 3.5, no R, strict) frame by frame.
  <venv python> fa_test_score.py --cap /mnt/d/FA26AI71_crash/crash_fa_test_v2 --runs '~/crash_outputs/test_fa/*' --out fa_test_v2.json
"""
import argparse, glob, json, math, os, sys
from collections import defaultdict
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warn_times as wt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cap", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    gt = defaultdict(dict)
    for r in wt.jl(f"{a.cap}/frames.jsonl"):
        gt[r["episode"]][r["frame_id"]] = r
    by, frames, ons, eq_frames, eq_diff = defaultdict(lambda: {"frames": 0, "onsets": 0}), 0, 0, 0, 0
    for d in sorted(glob.glob(os.path.expanduser(a.runs))):
        fc = wt.jl(wt.find(d, "fcw_frames")); ep = fc[0]["frame_id"].rsplit("_", 1)[0]; g = gt[ep]
        rep = wt.warnings(d, 3.5, None, True)
        prev = False
        for r in fc:
            x = g.get(r["frame_id"])
            eq_frames += 1; eq_diff += bool(r["warning"]) != bool(rep.get(r["frame_id"]))
            if x is None or x["t_s"] < wt.WARM_S:
                prev = bool(r["warning"]); continue
            sc = x["scenario"]; by[sc]["frames"] += 1; frames += 1
            lead_ok = x.get("gt_gap_m") is not None and x.get("lead_speed_mps") is not None
            closing = lead_ok and x["gt_speed_mps"] - x["lead_speed_mps"] > 0.3
            if r["warning"] and not prev and (not lead_ok or not closing or wt.gt_ttc(x) >= 4.0):
                ons += 1; by[sc]["onsets"] += 1
            prev = bool(r["warning"])
    m = frames * 0.1 / 60
    ci = [chi2.ppf(0.025, 2 * ons) / 2 / m * 10 if ons else 0.0, chi2.ppf(0.975, 2 * ons + 2) / 2 / m * 10]
    out = {"schema": "crash-fa-test-v1", "minutes": round(m, 2), "false_onsets": ons, "per_10min": ons / m * 10, "ci95_per_10min": ci,
           "by_scenario": {k: dict(v, per_10min=v["onsets"] / (v["frames"] * 0.1 / 60) * 10) for k, v in by.items()},
           "runtime_vs_replay": {"frames": eq_frames, "warning_differ": eq_diff}}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
