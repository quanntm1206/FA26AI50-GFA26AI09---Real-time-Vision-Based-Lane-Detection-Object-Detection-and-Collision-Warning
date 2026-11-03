"""Brake check (crash_closed_loop_v1 step 3): pass-2 min gap vs analytic prediction from pass-1 state at t_brake.
Prediction: stop distance from the pass-2 speed trace itself (integrated) and from v0^2 / (2 a_mean) with a_mean over the whole stop."""
import json, sys
p1, p2 = sys.argv[1], sys.argv[2]
r1 = [json.loads(l) for l in open(p1 + "/frames.jsonl")]; r2 = [json.loads(l) for l in open(p2 + "/frames.jsonl")]
ep = r2[0]["episode"]; r1 = [r for r in r1 if r["episode"] == ep]
t_b = next(r["t_s"] for r in r2 if r.get("ego_braking"))
pre = [r for r in r2 if not r.get("ego_braking")]
same = all(abs(a["gt_gap_m"] - b["gt_gap_m"]) < 1e-3 and abs(a["gt_speed_mps"] - b["gt_speed_mps"]) < 1e-3 for a, b in zip(r1, pre))
s0 = max([r for r in r1 if r["t_s"] <= t_b], key=lambda r: r["t_s"])
br = [r for r in r2 if r.get("ego_braking")]
t_stop = next((r["t_s"] for r in br if r["gt_speed_mps"] < 0.1), br[-1]["t_s"])
a_mean = s0["gt_speed_mps"] / max(t_stop - t_b, 1e-6)
pred_gap = s0["gt_gap_m"] - s0["gt_speed_mps"] ** 2 / (2 * a_mean)
obs = min(r["gt_gap_m"] for r in r2)
out = {"episode": ep, "prefix_identical_to_pass1": same, "t_brake_s": t_b, "v0_mps": s0["gt_speed_mps"], "gap0_m": s0["gt_gap_m"],
       "t_stop_s": t_stop, "a_mean_mps2": a_mean, "pred_min_gap_m": pred_gap, "obs_min_gap_m": obs, "abs_err_m": abs(pred_gap - obs)}
print(json.dumps(out, indent=1))
