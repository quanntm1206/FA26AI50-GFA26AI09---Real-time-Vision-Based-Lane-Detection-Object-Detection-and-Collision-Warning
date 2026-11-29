"""fcw_lead_klt_v1 (protocol_v1.json): dev grid signal x corridor-lead strictness x range gate. Strict FA definition everywhere.
  <venv python> lead_grid.py --out lead_grid_dev_v1.json
"""
import argparse, glob, itertools, json, math, os, sys
from collections import defaultdict
import cv2
import numpy as np

sys.path[:0] = ["/mnt/e/FA26AI71_Quan/artifacts/fcw_klt_20261016", "/mnt/e/FA26AI71_Quan/artifacts/fcw_gate_20261016"]
import klt_ttc_dev as kd  # noqa: E402  (jl, find, klt_scale, lead, gt_ttc, WARM_S, paths)
import gate_grid as gg  # noqa: E402
from fcw_scale import FcwScale  # noqa: E402

CAP, H, A73F = kd.CAP, kd.H, kd.A73F


def load(d, corridor):
    risk = defaultdict(list)
    for r in kd.jl(kd.find(d, "track_range_risk")):
        risk[r["frame_id"]].append(r)
    asg = {}
    if corridor:
        for c in kd.jl(kd.find(d, "corridor_frames")):
            asg[c["frame_id"]] = {str(a["track_id"]): a for a in c.get("assignments", []) if a.get("track_id") is not None}
    return [(t["frame_id"], int(t["timestamp_ns"]), t, risk.get(t["frame_id"], []), asg.get(t["frame_id"])) for t in kd.jl(kd.find(d, "track_frames"))]


def bins_for(asg, strict):
    if asg is None:
        return None
    out = {}
    for tid, a in asg.items():
        ok = a.get("bin") == "ego"
        if strict:
            ok = ok and (a.get("overlap_ego") or 0) >= 0.5 and a.get("lateral_offset_from_center_m") is not None and abs(a["lateral_offset_from_center_m"]) <= 1.0
        out[tid] = "ego" if ok else "other"
    return out


def episode(frames, signal, strict, R, imgpath, corridor):
    f = FcwScale(lead_source="lane+corridor" if corridor else "lane")
    hist, gray, streak, out = [], {}, 0, {}
    for n, (fid, ts, tr, rows, asg) in enumerate(frames):
        o = f.update(fid, ts, tr, rows, bins_for(asg, strict))
        lid = o["lead_track_id"]
        box = next((x["bbox_xyxy_px"] for x in tr.get("detections", []) if str(x.get("track_id")) == lid), None) if lid else None
        hist.append((fid, ts, lid, box))
        rng = next(((r.get("fused") or {}).get("range_longitudinal_m") for r in rows if str(r.get("track_id")) == lid), None)
        ttc = o["ttc_scale_s"]
        if signal == "klt":
            ttc = None
            if n >= kd.K and lid is not None and box is not None and all(hist[n - q][2] == lid for q in range(1, kd.K + 1)):
                f0, ts0, _, b0 = hist[n - kd.K]
                for k in (f0, fid):
                    if k not in gray:
                        gray[k] = cv2.imread(imgpath(k), cv2.IMREAD_GRAYSCALE)
                if gray[f0] is not None and gray[fid] is not None and b0 is not None:
                    s, _ = kd.klt_scale(gray[f0], gray[fid], b0); dt = (ts - ts0) / 1e9
                    if s is not None and s > 1.0001 and dt > 0:
                        ttc = dt / (s - 1.0)
            for k in [k for k in gray if k not in {h[0] for h in hist[-kd.K - 1:]}]:
                gray.pop(k)
        ok = ttc is not None and ttc < 3.5 and (R is None or (rng is not None and rng <= R))
        streak = streak + 1 if ok else 0
        out[fid] = streak >= 2
    return out


def runs(pattern, gt=None):
    r = {}
    for d in sorted(glob.glob(pattern)):
        p = kd.find(d, "track_frames")
        if p is None:
            continue
        ep = kd.jl(p)[0]["frame_id"].rsplit("_", 1)[0]
        if gt is None or ep in gt:
            r[ep] = d
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    g1 = gg.gt_by_ep(f"{CAP}/capture_fcw_v1/frames.jsonl"); r1 = runs(f"{CAP}/pipeline_runs_fcw_v1/*", g1)
    g6 = gg.gt_by_ep(f"{CAP}/capture_v6/frames.jsonl"); r6 = runs(f"{CAP}/pipeline_runs_v6_full/*", g6)
    gs = gg.gt_by_ep("/mnt/c/safegap_carla/capture_v2/frames.jsonl")
    rs = {k: v for k, v in runs(f"{H}/khang_proto_v1/carla_safegap_outputs/*_carla", gs).items() if "_fps0" not in v}
    gf = gg.gt_by_ep(f"{CAP}/capture_fa_v1/frames.jsonl"); rf = runs(f"{H}/fa_v1_outputs/*_fa1", gf)
    ra = runs(f"{H}/fcwa73v2_outputs/*_fcwa73v2")
    cache = {}
    def L(d, corridor):
        if (d, corridor) not in cache:
            cache[(d, corridor)] = load(d, corridor)
        return cache[(d, corridor)]
    v6img = lambda ep: (lambda f: f"{CAP}/capture_v6/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg")
    sgimg = lambda ep: (lambda f: f"/mnt/c/safegap_carla/capture_v2/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg")
    grid = []
    for signal, strict, R in itertools.product(["box_E4", "klt"], [False, True], [None, 30]):
        tt = []
        for ep, d in r1.items():
            w = episode(L(d, False), signal, strict, R, lambda f, ep=ep: f"{CAP}/capture_fcw_v1/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg", False)
            e = [x for x in g1[ep] if x["t_s"] >= gg.WARM_S]
            i = next((j for j, x in enumerate(e) if gg.gt_ttc(x) < 3.0), None)
            if i is None:
                continue
            j = next((k for k in range(max(0, i - 30), len(e)) if w.get(e[k]["frame_id"])), None)
            tt.append(gg.gt_ttc(e[j]) if j is not None else -1.0)
        v = np.array(tt)
        def fa_pool(rr, gt, img):
            frames = ons = 0
            for ep, d in rr.items():
                w = episode(L(d, False), signal, strict, R, img(ep), False); prev = False
                for x in gt[ep]:
                    if x["t_s"] < gg.WARM_S:
                        continue
                    frames += 1; ww = bool(w.get(x["frame_id"]))
                    lead_ok = x.get("gt_gap_m") is not None and x.get("lead_speed_mps") is not None
                    if ww and not prev and (gg.fa_ttc(x) >= 3.0 or not lead_ok):
                        ons += 1
                    prev = ww
            m = frames * 0.1 / 60
            return {"minutes": round(m, 2), "onsets": ons, "per_10min": ons / m * 10 if m else None}
        p_car = {**{}, **fa_pool({**r6, **rs}, {**g6, **gs}, lambda ep: (v6img(ep) if ep in g6 else sgimg(ep)))}
        p_fa = fa_pool(rf, gf, lambda ep: (lambda f: f"{CAP}/capture_fa_v1/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg"))
        frames = ons = 0
        for clip, d in ra.items():
            fr = L(d, True); w = episode(fr, signal, strict, R, lambda f: f"{A73F}/{clip}/{f}.jpg", True); prev = False
            for fid, *_ in fr:
                frames += 1; ww = bool(w.get(fid)); ons += ww and not prev; prev = ww
        p_a = {"minutes": round(frames / 600, 2), "onsets": ons, "per_10min": ons / (frames / 600) * 10}
        row = {"signal": signal, "corridor_strict": strict, "R_max_m": R, "events": len(v), "warned_ge_2.0s": int((v >= 2).sum()),
               "warned_ge_1.5s": int((v >= 1.5).sum()), "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None,
               "fa_carfollow": p_car, "fa_carla_fa_v1": p_fa, "fa_a73_v2": p_a}
        row["qualifies"] = all(p["per_10min"] is not None and p["per_10min"] <= 1.0 for p in (p_car, p_fa, p_a))
        grid.append(row)
        print(signal, strict, R, row["warned_ge_2.0s"], round(p_car["per_10min"], 2), round(p_fa["per_10min"], 2), round(p_a["per_10min"], 2), row["qualifies"], flush=True)
    ok = [g for g in grid if g["qualifies"]]
    best = max(ok, key=lambda g: (g["warned_ge_2.0s"], -(g["fa_carfollow"]["onsets"] + g["fa_carla_fa_v1"]["onsets"] + g["fa_a73_v2"]["onsets"]))) if ok else None
    json.dump({"schema": "fcw-lead-klt-grid-dev-v1", "grid": grid, "selected": best}, open(a.out, "w"), indent=1)
    print("SELECTED", best and {k: best[k] for k in ("signal", "corridor_strict", "R_max_m", "warned_ge_2.0s")})


if __name__ == "__main__":
    main()
