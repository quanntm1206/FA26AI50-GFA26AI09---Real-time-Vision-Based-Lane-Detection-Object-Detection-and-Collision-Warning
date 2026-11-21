"""amendment 14 step 3: offline replay of Khang's v13 depth / TTC (Distance_TTC_v2 dtt.v13.online) on the boxes of a phone run on clip 130656.

Input: a phone run (tracks.csv, events.csv), the clip and the v13 deploy bundle. Every tracks.csv frame (frame_id order) feeds its real rows
(predicted == 0) to OnlineDepth / OnlineTTC with the clip frame at the row's video_ms (gray for KLT, RGB for the L1 / OX-M heads; the
bitmap is the 1920x1080 clip frame). Camera: the app's intrinsics fy = fx = RangeSizePrior.REF_FY * W / REF_WIDTH (2663.16 * W / 4000),
cx = W / 2, cy = H / 2. App classes -> KITTI prior classes as HUONG_DAN_QUAN.md (bus -> Truck, rider / motorcycle / bicycle -> Cyclist).

The lead is the phone's (is_lead == 1 row of the frame, kept for every variant). A variant's lead range / TTC is the last real estimate of
that track (<= 0.5 s old). The same warning logic is applied to every variant, the phone's own logged values included ("phone"):
  ttc_gate on40 (TtcGate.kt S1d): track history >= 1.0 s, range <= 40 m, closing = range / ttc <= 25 m/s, ttc > 0;
  level 2 when ttc <= 1.5 s, 1 when ttc <= 2.7 s (DepthTtcStage levels), else 0; closing speed range / ttc > 0.5 m/s (Khang's rule).
Onsets = rising edges of the lead level >= 1 inside [--lo-s, --hi-s); labels (labels_a12.json) give real / false / doubtful / unlabelled
(pc_match_score.label_of). "phone_logged" lists the run's events.csv onsets (pc_match_score.phone_onsets) to show how close the replay
logic is to the app (no hysteresis / LeadHold in the replay, so the counts can differ; compare variants with each other).

  PYTHONPATH=src python scripts/phone/v13_replay.py --run <run dir> --clip a73_130656_20min.mp4 --dtt D:/FA26AI71_pipe/Distance_TTC_v2 \
      --labels labels_a12.json --out v13_replay.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_match_score import label_of, phone_onsets  # noqa: E402

REF_FY, REF_WIDTH = 2663.16, 4000.0
CLS = {"car": "Car", "truck": "Truck", "bus": "Truck", "pedestrian": "Pedestrian", "rider": "Cyclist", "motorcycle": "Cyclist",
       "bicycle": "Cyclist"}
GATE_MIN_HISTORY_S, GATE_MAX_RANGE_M, MAX_CLOSING_MPS, MIN_CLOSING_MPS = 1.0, 40.0, 25.0, 0.5
WARN_S, CRIT_S, MAX_EST_AGE_S = 2.7, 1.5, 0.5
VARIANTS = {"d5_ekfh": ("math", None), "d5_t3": ("math", "math"), "l1_t3": ("model", "math"), "l1_oxm": ("model", "model")}


def level_of(rng: float, ttc: float, hist_s: float) -> int:
    """Warning level of one lead sample under the replay rule (gate on40 + TTC levels + closing > 0.5 m/s)."""
    if not (np.isfinite(rng) and np.isfinite(ttc)) or ttc <= 0 or hist_s < GATE_MIN_HISTORY_S or rng > GATE_MAX_RANGE_M:
        return 0
    closing = rng / ttc
    if closing > MAX_CLOSING_MPS or closing <= MIN_CLOSING_MPS:
        return 0
    return 2 if ttc <= CRIT_S else (1 if ttc <= WARN_S else 0)


def onsets(times: list[float], levels: list[int], lo: float, hi: float) -> list[float]:
    out, prev = [], 0
    for t, lv in zip(times, levels):
        if lv >= 1 and prev < 1 and lo <= t < hi:
            out.append(t)
        prev = lv
    return out


def lead_series(lead: pd.DataFrame, est: dict, first_seen: dict, phone_ttc: bool = False) -> tuple[list[float], list[int], list[float]]:
    """Per lead frame: time (s), level, range (nan when no estimate); phone_ttc: the TTC is the row's logged ttc_s (d5_ekfh)."""
    ts, lv, rg = [], [], []
    for r in lead.itertuples():
        t = r.video_ms / 1000.0
        h = est.get(r.track_id)
        i = bisect.bisect_right(h[0], t) - 1 if h else -1
        if i < 0 or t - h[0][i] > MAX_EST_AGE_S:
            z, ttc = np.nan, np.nan
        else:
            z, ttc = h[1][i], h[2][i]
        if phone_ttc:
            ttc = r.ttc_s if pd.notna(r.ttc_s) else np.nan
        ts.append(t)
        rg.append(z)
        lv.append(level_of(z, ttc, t - first_seen.get(r.track_id, t)))
    return ts, lv, rg


def summarize(name: str, ts, lv, rg, labels, lo, hi, lead_ids) -> dict:
    on = onsets(ts, lv, lo, hi)
    lab = [label_of(t, labels) for t in on] if labels else []
    real_hit = sum(any(t0 - 1.0 <= t <= t1 + 1.0 for t in on) for t0, t1 in (labels or {}).get("real", []) if lo <= t0 < hi)
    jit = [abs(b - a) / a for a, b, i, j in zip(rg, rg[1:], lead_ids, lead_ids[1:]) if i == j and np.isfinite(a) and np.isfinite(b) and a > 0]
    w = [(t, l) for t, l in zip(ts, lv) if lo <= t < hi]
    flips = sum(1 for (_, a), (_, b) in zip(w, w[1:]) if a != b)
    return {"variant": name, "onsets": [round(t, 2) for t in on], "labels": lab, "false": lab.count("false"), "real_scenes_hit": real_hit,
            "unlabelled": lab.count("unlabelled"), "doubtful": lab.count("doubtful"),
            "lead_range_jitter_rel_p50": float(np.median(jit)) if jit else None, "level_flips_per_min": flips / max((hi - lo) / 60.0, 1e-9)}


def run_variant(tr: pd.DataFrame, frames, cap_frames, dep, ON, mode_d: str, mode_t: str, W: int, H: int) -> dict:
    import cv2
    fy = REF_FY * W / REF_WIDTH
    cam = dict(fx=fy, fy=fy, cx=W / 2.0, cy=H / 2.0, img_w=W, img_h=H)
    depth = ON.OnlineDepth(dep, mode_d, dep["ekf_params"], fps=10.0)
    ttc = ON.OnlineTTC(dep, mode_t, dep["ekf_params"], dep["ttc"]["min_age"]) if mode_t else None
    est = {}
    for fid, rows in frames:
        t = rows.video_ms.iloc[0] / 1000.0
        bgr = cap_frames(int(rows.video_ms.iloc[0]))
        objs = [dict(track_id=int(r.track_id), prior_cls=CLS.get(r.cls, "Car"), box=[float(r.x1), float(r.y1), float(r.x2), float(r.y2)])
                for r in rows.itertuples()]
        if not objs or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        z = [zz for zz, _ in depth.update(t, objs, cam, rgb)]
        if ttc is None:
            rate = [np.nan] * len(objs)
        else:
            img_t = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if mode_t == "math" else rgb
            rate = ttc.update(t, objs, fy, img_t)
        for o, zz, rr in zip(objs, z, rate):
            h = est.setdefault(o["track_id"], ([], [], []))   # per track, time-ordered: t, range, ttc
            h[0].append(t)
            h[1].append(zz)
            h[2].append(1.0 / rr if rr is not None and np.isfinite(rr) and rr > 0 else np.nan)
        depth.prune(t, 1.0)
        if ttc is not None:
            ttc.prune(t, 1.0)
    return est


class ClipReader:
    """Sequential clip reader: frame nearest to (at or after) a non-decreasing video_ms."""
    def __init__(self, path: Path):
        import cv2
        self.cv2, self.cap = cv2, cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.i, self.img = -1, None

    def __call__(self, ms: int):
        want = int(round(ms * self.fps / 1000.0))
        while self.i < want:
            ok, img = self.cap.read()
            if not ok:
                return self.img
            self.i, self.img = self.i + 1, img
        return self.img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--dtt", type=Path, required=True, help="Distance_TTC_v2 checkout (ttc/dev-oxs-v13-20261121)")
    ap.add_argument("--deploy", type=Path, default=None, help="default <dtt>/results/v13_deploy/deploy.json")
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--variants", default="d5_ekfh,d5_t3,l1_t3,l1_oxm")
    ap.add_argument("--lo-s", type=float, default=316.0)
    ap.add_argument("--hi-s", type=float, default=898.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.dtt / "src"))
    from dtt.v13 import online as ON
    dep = ON.load_deploy(a.deploy or a.dtt / "results" / "v13_deploy" / "deploy.json")
    labels = json.loads(a.labels.read_text(encoding="utf-8")) if a.labels else None
    tr = pd.read_csv(a.run / "tracks.csv")
    tr = tr[tr.video_ms <= a.hi_s * 1000 + 2000]
    real = tr[tr.predicted == 0]
    frames = [(f, g) for f, g in real.groupby("frame_id", sort=True)]
    lead = tr[tr.is_lead == 1].sort_values("frame_id")
    first_seen = tr.groupby("track_id").video_ms.min().div(1000.0).to_dict()
    lead_ids = lead.track_id.tolist()
    res = []
    # the phone's own logged range / TTC through the same replay rule
    ph = {}
    ts, lv, rg = [], [], []
    for r in lead.itertuples():
        t = r.video_ms / 1000.0
        ts.append(t)
        rg.append(r.range_m if pd.notna(r.range_m) else np.nan)
        lv.append(level_of(rg[-1], r.ttc_s if pd.notna(r.ttc_s) else np.nan, t - first_seen.get(r.track_id, t)))
    res.append(summarize("phone", ts, lv, rg, labels, a.lo_s, a.hi_s, lead_ids))
    W, H = 1920, 1080
    for name in [v.strip() for v in a.variants.split(",") if v.strip()]:
        md, mt = VARIANTS[name]
        est = run_variant(tr, frames, ClipReader(a.clip), dep, ON, md, mt, W, H)
        ts, lv, rg = lead_series(lead, est, first_seen, phone_ttc=mt is None)
        res.append(summarize(name, ts, lv, rg, labels, a.lo_s, a.hi_s, lead_ids))
        print(json.dumps({k: res[-1][k] for k in ("variant", "false", "real_scenes_hit", "unlabelled", "level_flips_per_min")}), flush=True)
    logged = [t for t in phone_onsets(a.run, a.lo_s, a.hi_s)]
    out = {"params": {"run": str(a.run), "clip": str(a.clip), "deploy": str(a.deploy or "default"), "lo_s": a.lo_s, "hi_s": a.hi_s,
                      "fy": REF_FY * W / REF_WIDTH, "bitmap": [W, H]},
           "phone_logged_onsets": [round(t, 2) for t in logged], "variants": res}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({r["variant"]: (r["false"], r["real_scenes_hit"]) for r in res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
