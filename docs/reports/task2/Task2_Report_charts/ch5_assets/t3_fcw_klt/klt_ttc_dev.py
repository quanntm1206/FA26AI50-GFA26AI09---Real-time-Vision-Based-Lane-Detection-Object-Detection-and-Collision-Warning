"""EXPLORATORY, DEV ONLY: feature-track (KLT) scale-change TTC for the FCW lead vs the E4 box-height rule.
Lead per frame = runtime fcw_scale.lead() (lane; lane+corridor on A73). Scale s = median over point pairs of |pi-pj|_t / |pi-pj|_{t-k}
from Shi-Tomasi corners in the lead box at t-k tracked by pyramidal LK to t (k = 3 frames = 0.3 s at 10 Hz); TTC = k*dt / (s - 1) if s > 1.
Warning = TTC < 3.5 s on 2 consecutive frames AND >= MIN_PTS tracked points AND same lead over the k-frame window.
Pools (all dev): FCW v1 timing, CARLA FA set v1, A73 v2 clips (all 86 onsets were labelled, 0 true -> every onset counted false).
  <venv python> klt_ttc_dev.py --out klt_dev_v1.json
"""
import argparse, glob, gzip, json, math, os, sys
from collections import defaultdict
import cv2
import numpy as np

RT = "/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/Phân chia/Integration_Triet_Khang/runtime"
SC = "/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016"
sys.path[:0] = [RT, SC]
from fcw_scale import lead  # noqa: E402
from score_ttc import gt_ttc, WARM_S  # noqa: E402

CAP = "/mnt/e/FA26AI71_Quan/carla_captures"; H = os.path.expanduser("~"); A73F = "/mnt/e/FA26AI71_Quan/a73_10hz"
K, THR, DEB, MIN_PTS = 3, 3.5, 2, 8


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(d, stem):
    for c in (f"{d}/{stem}.jsonl", f"{d}/{stem}.jsonl.gz", f"{d}/runtime/parallel/{stem}.jsonl", f"{d}/runtime/parallel/{stem}.jsonl.gz"):
        if os.path.exists(c):
            return c


def load(d, corridor):
    risk = defaultdict(list)
    for r in jl(find(d, "track_range_risk")):
        risk[r["frame_id"]].append(r)
    bins = {}
    if corridor:
        for c in jl(find(d, "corridor_frames")):
            bins[c["frame_id"]] = {str(a["track_id"]): a["bin"] for a in c.get("assignments", []) if a.get("track_id") is not None}
    out = []
    for t in jl(find(d, "track_frames")):
        fid = t["frame_id"]; ld = lead(risk.get(fid, []), bins.get(fid) if corridor else None)
        tid = str(ld["track_id"]) if ld else None
        box = next((x["bbox_xyxy_px"] for x in t.get("detections", []) if str(x.get("track_id")) == tid), None) if tid else None
        out.append((fid, int(t["timestamp_ns"]), tid, box))
    return out


def klt_scale(img0, img1, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = img0.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, 0
    m = np.zeros_like(img0); m[y0:y1, x0:x1] = 255
    p0 = cv2.goodFeaturesToTrack(img0, maxCorners=60, qualityLevel=0.01, minDistance=3, mask=m)
    if p0 is None or len(p0) < MIN_PTS:
        return None, 0 if p0 is None else len(p0)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, winSize=(15, 15), maxLevel=3)
    ok = st.ravel() == 1
    a, b = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
    if len(a) < MIN_PTS:
        return None, len(a)
    i, j = np.triu_indices(len(a), 1)
    da, db = np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1)
    keep = da > 4
    if keep.sum() < 10:
        return None, len(a)
    return float(np.median(db[keep] / da[keep])), len(a)


def run_episode(seq, imgpath):
    """seq: list of (fid, ts, tid, box). Returns {fid: warning} for both rules."""
    gray = {}
    def g(fid):
        if fid not in gray:
            im = cv2.imread(imgpath(fid), cv2.IMREAD_GRAYSCALE)
            gray[fid] = im
            if len(gray) > 2 * K + 2:
                gray.pop(next(iter(gray)))
        return gray[fid]
    streak, out = 0, {}
    for n in range(len(seq)):
        fid, ts, tid, box = seq[n]; ttc = None
        if n >= K and tid is not None and box is not None and all(seq[n - q][2] == tid for q in range(1, K + 1)):
            f0, ts0, _, b0 = seq[n - K]
            i0, i1 = g(f0), g(fid)
            if i0 is not None and i1 is not None and b0 is not None:
                s, npts = klt_scale(i0, i1, b0)
                dt = (ts - ts0) / 1e9
                if s is not None and s > 1.0 + 1e-4 and dt > 0:
                    ttc = dt / (s - 1.0)
        streak = streak + 1 if (ttc is not None and ttc < THR) else 0
        out[fid] = streak >= DEB
    return out


def latest_runs(pattern, eps=None, exclude=None):
    r = {}
    for d in sorted(glob.glob(pattern)):
        if exclude and exclude in d:
            continue
        p = find(d, "track_frames")
        if p is None:
            continue
        ep = jl(p)[0]["frame_id"].rsplit("_", 1)[0]
        if eps is None or ep in eps:
            r[ep] = d
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("exists")
    res = {}
    # FCW v1 timing
    gt = defaultdict(list)
    for r in jl(f"{CAP}/capture_fcw_v1/frames.jsonl"):
        gt[r["episode"]].append(r)
    tt = []
    for ep, d in latest_runs(f"{CAP}/pipeline_runs_fcw_v1/*", gt).items():
        w = run_episode(load(d, False), lambda f, ep=ep: f"{CAP}/capture_fcw_v1/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg")
        e = [x for x in sorted(gt[ep], key=lambda r: r["t_s"]) if x["t_s"] >= WARM_S]
        i = next((j for j, x in enumerate(e) if gt_ttc(x) < 3.0), None)
        if i is None:
            continue
        j = next((k for k in range(max(0, i - 30), len(e)) if w.get(e[k]["frame_id"])), None)
        tt.append(gt_ttc(e[j]) if j is not None else -1.0)
    v = np.array(tt)
    res["fcw_v1"] = {"events": len(v), "warned": int((v >= 0).sum()), "warned_ge_2.0s": int((v >= 2).sum()), "warned_ge_1.5s": int((v >= 1.5).sum()),
                     "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None}
    print("fcw_v1", res["fcw_v1"], flush=True)
    # CARLA FA set v1 (dev now)
    gf = defaultdict(dict)
    for r in jl(f"{CAP}/capture_fa_v1/frames.jsonl"):
        gf[r["episode"]][r["frame_id"]] = r
    frames = ons = 0
    for ep, d in latest_runs(f"{H}/fa_v1_outputs/*_fa1", gf).items():
        w = run_episode(load(d, False), lambda f, ep=ep: f"{CAP}/capture_fa_v1/frames/{ep}/{f.rsplit('_', 1)[1]}.jpg"); prev = False
        for fid, x in gf[ep].items():
            frames += 1; ww = bool(w.get(fid))
            c = (x["gt_speed_mps"] - x["lead_speed_mps"]) if x.get("lead_speed_mps") is not None else 0
            haz = x.get("gt_gap_m") is not None and c > 0.3 and x["gt_gap_m"] / c < 3.0
            ons += (ww and not haz) and not prev; prev = ww
    res["carla_fa_v1"] = {"minutes": frames / 600, "false_onsets": ons, "per_10min": ons / (frames / 600) * 10}
    print("carla_fa", res["carla_fa_v1"], flush=True)
    # A73 v2 clips (dev now)
    frames = ons = 0
    for clip, d in latest_runs(f"{H}/fcwa73v2_outputs/*_fcwa73v2").items():
        seq = load(d, True)
        w = run_episode(seq, lambda f, clip=clip: f"{A73F}/{clip}/{f}.jpg"); prev = False
        for fid, *_ in seq:
            frames += 1; ww = bool(w.get(fid)); ons += ww and not prev; prev = ww
        print("a73", clip, ons, flush=True)
    res["a73_v2_dev"] = {"minutes": frames / 600, "onsets": ons, "per_10min": ons / (frames / 600) * 10}
    res["reference_E4_same_pools"] = {"fcw_v1_ge_2s": "31/51 (gate grid R=none,A=0)", "carla_fa_v1_per_10min": 5.67, "a73_v2_onsets_per_10min": 28.7}
    res["params"] = {"K": K, "THR": THR, "DEB": DEB, "MIN_PTS": MIN_PTS}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
