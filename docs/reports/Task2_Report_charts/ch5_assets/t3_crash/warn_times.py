"""crash_closed_loop_v1: first urgent-warning time per episode from pass-1 runtime outputs (replay of runtime FcwScale, a85005b),
plus brake schedules (t_w + 1.2 s) and the oracle schedule (GT TTC = 2.4 s, + 1.2 s).
  <venv python> warn_times.py --cap <pass1 capture> --runs '<glob of runtime run dirs>' --thr 3.5 [--R 30] [--strict] --brake 1.0 --out sched.json [--oracle oracle.json]
"""
import argparse, glob, gzip, json, math, os, sys
from collections import defaultdict

RT = "/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/Phân chia/Integration_Triet_Khang/runtime"
sys.path.insert(0, RT)
from fcw_scale import FcwScale  # noqa: E402

REACTION_S, ORACLE_TTC_S, WARM_S = 1.2, 2.4, 2.0


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(d, stem):
    for c in (f"{d}/runtime/parallel/{stem}.jsonl", f"{d}/runtime/parallel/{stem}.jsonl.gz", f"{d}/{stem}.jsonl", f"{d}/{stem}.jsonl.gz"):
        if os.path.exists(c):
            return c


def strict_bins(asg):
    if asg is None:
        return None
    return {tid: ("ego" if a.get("bin") == "ego" and (a.get("overlap_ego") or 0) >= 0.5 and a.get("lateral_offset_from_center_m") is not None
                  and abs(a["lateral_offset_from_center_m"]) <= 1.0 else "other") for tid, a in asg.items()}


def warnings(run_dir, thr, R, strict, debounce=2):
    risk = defaultdict(list)
    for r in jl(find(run_dir, "track_range_risk")):
        risk[r["frame_id"]].append(r)
    asg = {}
    cp = find(run_dir, "corridor_frames")
    if cp:
        for c in jl(cp):
            asg[c["frame_id"]] = {str(a["track_id"]): a for a in c.get("assignments", []) if a.get("track_id") is not None}
    f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor" if strict else "lane")
    streak, out = 0, {}
    for t in jl(find(run_dir, "track_frames")):
        fid = t["frame_id"]; rows = risk.get(fid, [])
        bins = strict_bins(asg.get(fid)) if strict else None
        o = f.update(fid, int(t["timestamp_ns"]), t, rows, bins)
        lid = o["lead_track_id"]
        rng = next(((r.get("fused") or {}).get("range_longitudinal_m") for r in rows if str(r.get("track_id")) == lid), None)
        ok = o["ttc_scale_s"] is not None and o["ttc_scale_s"] < thr and (R is None or (rng is not None and rng <= R))
        streak = streak + 1 if ok else 0
        out[fid] = streak >= debounce
    return out


def gt_ttc(r):
    if r.get("gt_gap_m") is None or r.get("lead_speed_mps") is None:
        return math.inf
    c = r["gt_speed_mps"] - r["lead_speed_mps"]
    return r["gt_gap_m"] / c if c > 0.3 else math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--thr", type=float, default=3.5)
    ap.add_argument("--R", type=float, default=None); ap.add_argument("--strict", action="store_true"); ap.add_argument("--brake", type=float, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--oracle"); ap.add_argument("--detail")
    a = ap.parse_args()
    gt = defaultdict(list)
    for r in jl(f"{a.cap}/frames.jsonl"):
        gt[r["episode"]].append(r)
    runs = {}
    for d in sorted(glob.glob(a.runs)):
        p = find(d, "track_frames")
        if p:
            runs[jl(p)[0]["frame_id"].rsplit("_", 1)[0]] = d
    sched, oracle, detail = {}, {}, {}
    for ep, rows in gt.items():
        rows = sorted(rows, key=lambda r: r["t_s"])
        tw = None
        if ep in runs:
            w = warnings(runs[ep], a.thr, a.R, a.strict)
            tw = next((r["t_s"] for r in rows if r["t_s"] >= WARM_S and w.get(r["frame_id"])), None)
        ped = rows[0].get("scenario") == "PED"
        to = next((r["t_s"] for r in rows if r["t_s"] >= WARM_S and (not ped or r.get("phase") == "cross") and gt_ttc(r) <= ORACLE_TTC_S), None)
        gt_at_w = next((gt_ttc(r) for r in rows if tw is not None and r["t_s"] >= tw), None)
        detail[ep] = {"has_run": ep in runs, "t_warn_s": tw, "gt_ttc_at_warn_s": gt_at_w, "t_oracle_s": to}
        if tw is not None:
            sched[ep] = {"t_brake_s": round(tw + REACTION_S, 3), "brake": a.brake}
        if to is not None:
            oracle[ep] = {"t_brake_s": round(to + REACTION_S, 3), "brake": a.brake}
    json.dump(sched, open(a.out, "w"), indent=1)
    if a.oracle:
        json.dump(oracle, open(a.oracle, "w"), indent=1)
    if a.detail:
        json.dump({"rule": {"thr": a.thr, "R": a.R, "strict": a.strict, "reaction_s": REACTION_S, "brake": a.brake}, "episodes": detail}, open(a.detail, "w"), indent=1)
    print(json.dumps(detail, indent=1))


if __name__ == "__main__":
    main()
