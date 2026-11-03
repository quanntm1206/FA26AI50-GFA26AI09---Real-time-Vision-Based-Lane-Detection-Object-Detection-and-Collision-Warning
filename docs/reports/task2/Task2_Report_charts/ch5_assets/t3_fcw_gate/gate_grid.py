"""fcw_gate_v1 (protocol_v1.json): offline replay of runtime FcwScale (a85005b) + gates R_max / A_min on DEV pools, then pick by the locked rule.
  <venv python> gate_grid.py --out gate_grid_dev_v1.json
"""
import argparse, glob, gzip, itertools, json, math, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

RT = "/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/Phân chia/Integration_Triet_Khang/runtime"
SC = "/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016"
sys.path[:0] = [RT, SC]
from fcw_scale import FcwScale  # noqa: E402
from score_ttc import gt_ttc, CLOSE_MIN, WARM_S  # noqa: E402

CAP = "/mnt/e/FA26AI71_Quan/carla_captures"
H = os.path.expanduser("~")
GRID_R, GRID_A = [None, 40, 30, 20], [0, 5, 10]


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(d, stem):
    for c in (f"{d}/{stem}.jsonl", f"{d}/{stem}.jsonl.gz", f"{d}/runtime/parallel/{stem}.jsonl", f"{d}/runtime/parallel/{stem}.jsonl.gz", f"{d}/hook/{stem}.jsonl"):
        if os.path.exists(c):
            return c
    return None


def load_run(d, with_corridor=False):
    tr, rr = find(d, "track_frames"), find(d, "track_range_risk")
    if tr is None or rr is None:
        return None
    risk = defaultdict(list)
    for r in jl(rr):
        risk[r["frame_id"]].append(r)
    bins = {}
    if with_corridor:
        for c in jl(find(d, "corridor_frames")):
            bins[c["frame_id"]] = {str(a["track_id"]): a["bin"] for a in c.get("assignments", []) if a.get("track_id") is not None}
    return [(t["frame_id"], int(t["timestamp_ns"]), t, risk.get(t["frame_id"], []), bins.get(t["frame_id"])) for t in jl(tr)]


def replay(frames, R, A, lead_source):
    f = FcwScale(lead_source=lead_source); age, prev, streak, out = 0, None, 0, {}
    for fid, ts, tr, rows, bins in frames:
        o = f.update(fid, ts, tr, rows, bins)
        lid = o["lead_track_id"]
        age = age + 1 if (lid is not None and lid == prev) else (1 if lid is not None else 0); prev = lid
        rng = next(((r.get("fused") or {}).get("range_longitudinal_m") for r in rows if str(r.get("track_id")) == lid), None)
        ok = o["ttc_scale_s"] is not None and o["ttc_scale_s"] < 3.5 and (R is None or (rng is not None and rng <= R)) and age >= A
        streak = streak + 1 if ok else 0
        out[fid] = streak >= 2
    return out


def gt_by_ep(path):
    g = defaultdict(list)
    for r in jl(path):
        g[r["episode"]].append(r)
    return {k: sorted(v, key=lambda r: r["t_s"]) for k, v in g.items()}


def runs_by_ep(pattern, gt, exclude=None, corridor=False):
    out = {}
    for d in sorted(glob.glob(pattern)):
        if exclude and exclude in d:
            continue
        fr = load_run(d, corridor)
        if not fr:
            continue
        ep = fr[0][0].rsplit("_", 1)[0]
        if gt is None or ep in gt:
            out[ep] = fr  # latest run per episode wins (sorted by timestamp prefix)
    return out


def fa_ttc(x):
    if x.get("gt_gap_m") is None or x.get("lead_speed_mps") is None:
        return math.inf
    c = x["gt_speed_mps"] - x["lead_speed_mps"]
    return x["gt_gap_m"] / c if c > 0.3 else math.inf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    g1 = gt_by_ep(f"{CAP}/capture_fcw_v1/frames.jsonl"); r1 = runs_by_ep(f"{CAP}/pipeline_runs_fcw_v1/*", g1)
    g6 = gt_by_ep(f"{CAP}/capture_v6/frames.jsonl"); r6 = runs_by_ep(f"{CAP}/pipeline_runs_v6_full/*", g6)
    gs = gt_by_ep("/mnt/c/safegap_carla/capture_v2/frames.jsonl"); rs = runs_by_ep(f"{H}/khang_proto_v1/carla_safegap_outputs/*_carla", gs, exclude="_fps0")
    gf = gt_by_ep(f"{CAP}/capture_fa_v1/frames.jsonl"); rf = runs_by_ep(f"{H}/fa_v1_outputs/*_fa1", gf)
    ra = runs_by_ep(f"{H}/fcwa73_outputs/*_fcwa73", None, corridor=True)
    print("episodes", len(r1), len(r6), len(rs), len(rf), len(ra), flush=True)
    grid = []
    for R, A in itertools.product(GRID_R, GRID_A):
        # timing on FCW v1
        tt = []
        for ep, fr in r1.items():
            w = replay(fr, R, A, "lane"); e = [x for x in g1[ep] if x["t_s"] >= WARM_S]
            i = next((j for j, x in enumerate(e) if gt_ttc(x) < 3.0), None)
            if i is None:
                continue
            j = next((k for k in range(max(0, i - 30), len(e)) if w.get(e[k]["frame_id"])), None)
            tt.append(gt_ttc(e[j]) if j is not None else -1.0)
        v = np.array(tt)
        # FA pools
        def pool_gt(runs, gt, is_fa_set):
            frames = ons = 0
            for ep, fr in runs.items():
                w = replay(fr, R, A, "lane"); prev = False
                for x in gt[ep]:
                    if not is_fa_set and x["t_s"] < WARM_S:
                        continue
                    frames += 1; ww = bool(w.get(x["frame_id"]))
                    bad = ww and ((fa_ttc(x) >= 3.0) if is_fa_set else (gt_ttc(x) > 5 or x["gt_speed_mps"] - x["lead_speed_mps"] <= CLOSE_MIN))
                    ons += bad and not prev; prev = ww
            return {"minutes": frames * 0.1 / 60, "onsets": ons, "per_10min": ons / (frames * 0.1 / 60) * 10 if frames else None}
        p_car = pool_gt({**r6, **rs}, {**g6, **gs}, False)
        p_fa = pool_gt(rf, gf, True)
        frames = ons = 0
        for ep, fr in ra.items():
            w = replay(fr, R, A, "lane+corridor"); prev = False
            for fid, *_ in fr:
                frames += 1; ww = bool(w.get(fid)); ons += ww and not prev; prev = ww
        p_a73 = {"minutes": frames / 600, "onsets": ons, "per_10min": ons / (frames / 600) * 10}
        row = {"R_max_m": R, "A_min_frames": A, "events": len(v), "warned": int((v >= 0).sum()), "warned_ge_2.0s": int((v >= 2).sum()),
               "warned_ge_1.5s": int((v >= 1.5).sum()), "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None,
               "fa_carfollow_dev": p_car, "fa_carla_fa_set": p_fa, "fa_a73_dev": p_a73}
        row["qualifies"] = all(p["per_10min"] <= 1.0 for p in (p_car, p_fa, p_a73))
        grid.append(row); print(json.dumps({k: row[k] for k in ("R_max_m", "A_min_frames", "warned_ge_2.0s", "qualifies")}),
                                  round(p_car["per_10min"], 2), round(p_fa["per_10min"], 2), round(p_a73["per_10min"], 2), flush=True)
    ok = [g for g in grid if g["qualifies"]]
    tot = lambda g: g["fa_carfollow_dev"]["onsets"] + g["fa_carla_fa_set"]["onsets"] + g["fa_a73_dev"]["onsets"]
    best = max(ok, key=lambda g: (g["warned_ge_2.0s"], -tot(g), g["R_max_m"] or 1e9, -g["A_min_frames"])) if ok else None
    json.dump({"schema": "fcw-gate-grid-dev-v1", "grid": grid, "selected": best}, open(a.out, "w"), indent=1)
    print("SELECTED", None if best is None else {k: best[k] for k in ("R_max_m", "A_min_frames", "warned_ge_2.0s")})


if __name__ == "__main__":
    main()
