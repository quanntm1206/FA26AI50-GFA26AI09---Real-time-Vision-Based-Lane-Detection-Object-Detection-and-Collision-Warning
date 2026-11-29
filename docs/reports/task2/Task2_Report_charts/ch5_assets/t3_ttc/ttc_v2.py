"""ttc_v2_protocol_v1.json: temporally filtered monocular TTC estimators on existing runtime outputs.

  python ttc_v2.py --gt frames.jsonl --runs <dir> --name v6 --out ttc_v2_v6.json [--glob '*'] [--exclude _fps0]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from score_ttc import CLOSE_MIN, WARM_S, find, gt_ttc, jl, lead

HZ, THR, DEB = 10.0, 3.0, 3
EST = ["E1_runtime", "E2_scale_theilsen_1s", "E3_kalman_range_cv", "E4_kalman_logh_cv"]


def theil_sen(t, y):
    n = len(t)
    s = [(y[j] - y[i]) / (t[j] - t[i]) for i in range(n) for j in range(i + 1, n) if t[j] > t[i]]
    return float(np.median(s)) if s else None


class KF:
    """1-D constant-velocity Kalman filter, state [x, xdot]."""

    def __init__(self, q_acc, dt=1 / HZ):
        self.dt, self.q, self.x, self.P = dt, q_acc, None, None

    def step(self, z, r):
        F = np.array([[1, self.dt], [0, 1]]); G = np.array([[0.5 * self.dt ** 2], [self.dt]])
        Q = G @ G.T * self.q ** 2
        if self.x is None:
            self.x, self.P = np.array([z, 0.0]), np.diag([r ** 2, 10.0 ** 2])
            return self.x
        self.x = F @ self.x; self.P = F @ self.P @ F.T + Q
        if z is not None:
            H = np.array([[1.0, 0.0]]); S = H @ self.P @ H.T + r ** 2; K = self.P @ H.T / S
            self.x = self.x + (K * (z - H @ self.x)).ravel(); self.P = (np.eye(2) - K @ H) @ self.P
        return self.x


def episode(gt_rows, risk_rows, track_rows):
    risk = defaultdict(list)
    for r in risk_rows:
        risk[r["frame_id"]].append(r)
    boxes = {t["frame_id"]: {str(d.get("track_id")): d["bbox_xyxy_px"] for d in t.get("detections", []) if d.get("track_id") is not None}
             for t in track_rows}
    hist = defaultdict(list)
    kr, kh, cur = KF(3.0), KF(0.5), None
    streak = {e: 0 for e in EST}
    out = []
    for g in gt_rows:
        fid = g["frame_id"]; t = int(fid.rsplit("_", 1)[1]) / HZ
        for tid, b in boxes.get(fid, {}).items():
            if b[3] - b[1] > 2:
                hist[tid].append((t, math.log(b[3] - b[1])))
        ld = lead(risk.get(fid, []))
        tid = str(ld["track_id"]) if ld else None
        if tid != cur:
            kr, kh, cur = KF(3.0), KF(0.5), tid
        ttc = {e: None for e in EST}
        if ld is not None:
            rt = (ld.get("ttc") or {}).get("ttc_seconds")
            ttc["E1_runtime"] = rt if (rt is not None and math.isfinite(rt)) else None
            pts = [p for p in hist.get(tid, []) if t - 1.0 - 1e-6 <= p[0] <= t]
            if len(pts) >= 6:
                b = theil_sen([p[0] for p in pts], [p[1] for p in pts])
                ttc["E2_scale_theilsen_1s"] = 1 / b if (b is not None and b > 1e-6) else None
            sz = (ld.get("cues") or {}).get("size") or {}
            if sz.get("value_m") and sz.get("sigma_m"):
                x = kr.step(sz["value_m"], sz["sigma_m"])
                ttc["E3_kalman_range_cv"] = x[0] / -x[1] if x[1] < -0.3 else None
            if tid in boxes.get(fid, {}):
                bb = boxes[fid][tid]
                x = kh.step(math.log(max(bb[3] - bb[1], 2)), 0.02)
                ttc["E4_kalman_logh_cv"] = 1 / x[1] if x[1] > 0.01 else None
        warn = {}
        for e in EST:
            streak[e] = streak[e] + 1 if (ttc[e] is not None and ttc[e] < THR) else 0
            warn[e] = streak[e] >= DEB
        warn["E1_runtime"] = warn["E1_runtime"] or any((r.get("risk") or {}).get("level") == "warning" for r in risk.get(fid, []))
        if g["t_s"] < WARM_S:
            continue
        out.append({"t": g["t_s"], "gt_ttc": gt_ttc(g), "closing": g["gt_speed_mps"] - g["lead_speed_mps"] > CLOSE_MIN, "ttc": ttc, "warn": warn})
    return out


def evaluate(eps):
    res = {}
    common = [x for e in eps for x in e if x["gt_ttc"] <= 10 and all(x["ttc"][k] is not None for k in EST)]
    minutes = sum(len(e) for e in eps) * 0.1 / 60
    for k in EST:
        allf = [x for e in eps for x in e if x["gt_ttc"] <= 10 and x["ttc"][k] is not None]
        nev = hit = 0; leads = []
        for e in eps:
            i = 0
            while i < len(e):
                if e[i]["gt_ttc"] < THR:
                    j = i
                    while j + 1 < len(e) and e[j + 1]["gt_ttc"] < THR:
                        j += 1
                    nev += 1
                    ws = [x["t"] for x in e if x["warn"][k] and e[i]["t"] - 1.0 <= x["t"] <= e[j]["t"]]
                    if ws:
                        hit += 1; leads.append(e[i]["t"] - ws[0])
                    i = j + 1
                else:
                    i += 1
        fa = sum(1 for e in eps for x in e if x["warn"][k] and (x["gt_ttc"] > 5 or not x["closing"]))
        res[k] = {"mae_common_s": float(np.mean([abs(x["ttc"][k] - x["gt_ttc"]) for x in common])) if common else None,
                  "n_common": len(common), "mae_own_s": float(np.mean([abs(x["ttc"][k] - x["gt_ttc"]) for x in allf])) if allf else None,
                  "coverage_own": len(allf) / max(1, sum(1 for e in eps for x in e if x["gt_ttc"] <= 10)),
                  "events": nev, "events_hit": hit, "event_recall": hit / nev if nev else None, "lead_times_s": leads,
                  "warned_before_start": sum(1 for v in leads if v > 0), "warning_frames": sum(1 for e in eps for x in e if x["warn"][k]),
                  "false_alarm_frames_per_min": fa / minutes if minutes else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True); ap.add_argument("--runs", type=Path, required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--glob", default="*"); ap.add_argument("--exclude", default=None); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("exists")
    gt = defaultdict(list)
    for r in jl(a.gt):
        gt[r["episode"]].append(r)
    runs = {}  # latest run per episode (sorted by timestamp prefix), as score_ttc.py
    for d in sorted(a.runs.glob(a.glob)):
        if not d.is_dir() or (a.exclude and a.exclude in d.name):
            continue
        pr, pt = find(d, "track_range_risk"), find(d, "track_frames")
        if pr is None or pt is None:
            continue
        rr = jl(pr)
        if not rr:
            continue
        ep = rr[0]["frame_id"].rsplit("_", 1)[0]
        if ep in gt:
            runs[ep] = (rr, pt)
    eps = [episode(sorted(gt[ep], key=lambda r: r["t_s"]), rr, jl(pt)) for ep, (rr, pt) in runs.items()]
    res = {"schema": "ttc-v2-estimators-v1", "dataset": a.name, "episodes": len(eps), "results": evaluate(eps)}
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, v in res["results"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "lead_times_s"}, "leads", v["lead_times_s"][:8])


if __name__ == "__main__":
    main()
