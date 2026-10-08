"""Corridor dropout eval (usage: python corridor_dropout_eval.py <lane_seq_dir> <out.json> <camera_profile_dir>).
lane_seq rows: {video_ms, lane_row, speed_mps, gyro_xyz, bearing_deg} (see corridor_v1 in REPORT). V1: held/virtual corridor vs measured lanes on A73 continuous CLRNet sequences (lane dropout simulation).
For each start frame with a valid measurement: warm up 30 frames with real lanes, then hide lanes for 50 frames (5 s) and
compare predicted ego boundaries with the per-frame measurement at x = 10 m and 20 m."""
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "runtime"), str(PKG.parents[1] / "src")]
import ego_corridor as ec  # noqa: E402
from lane_ground import lane_row_to_ground, load_camera_profile  # noqa: E402

SEQ = Path(sys.argv[1])
OUT = Path(sys.argv[2])
YAW_AXIS, YAW_SIGN = 0, 1.0  # gyro x, sign from correlation with -d(bearing)/dt (positive on all 4 sessions)
HORIZONS = [5, 10, 20, 30, 50]  # frames at 10 fps -> 0.5, 1, 2, 3, 5 s
XS = (10.0, 20.0)


def ref_of(g):
    if not g or not g.get("valid"):
        return None
    m = ec._measure_width_and_center(g["left_boundary_ground_points_m"], g["right_boundary_ground_points_m"])
    if m is None or not (ec.WIDTH_MIN_M <= m[0] <= ec.WIDTH_MAX_M):
        return None
    return m[0], ec._fit_centerline(m[1])


def bounds(w, c, x):
    yc = c[0] + c[1] * x + c[2] * x * x
    return yc + w / 2, yc - w / 2


variants = {
    "straight": dict(curvature_mode="straight", hold_ms=2000),
    "hold_shape": dict(curvature_mode="hold_shape", hold_ms=2000),
    "ego_motion": dict(curvature_mode="ego_motion", hold_ms=2000),
    "hold_shape_5s": dict(curvature_mode="hold_shape", hold_ms=5000),
    "ego_motion_5s": dict(curvature_mode="ego_motion", hold_ms=5000),
}
errs = {v: {h: [] for h in HORIZONS} for v in list(variants) + ["virtual_only", "virtual_median_pose", "reference_jitter"]}
widths_all = []
summary_sessions = {}
for f in sorted(SEQ.glob("*.jsonl")):
    ses = f.stem
    prof, meta = load_camera_profile(Path(sys.argv[3]) / f"{ses}.json")
    rows = [json.loads(l) for l in f.open(encoding="utf-8")]
    grounds = [lane_row_to_ground(r["lane_row"], prof) for r in rows]
    refs = [ref_of(g) for g in grounds]
    ts = [int(r["video_ms"] * 1e6) for r in rows]
    motion = [
        {"yaw_rate_rps": YAW_SIGN * r["gyro_xyz"][YAW_AXIS], "speed_mps": r["speed_mps"]} if r["gyro_xyz"] else None
        for r in rows
    ]
    valid = [i for i, r in enumerate(refs) if r is not None]
    ws = [refs[i][0] for i in valid]
    widths_all += ws
    summary_sessions[ses] = {"frames": len(rows), "valid_ref": len(valid), "width_median_m": round(float(np.median(ws)), 3),
                             "width_iqr_m": [round(float(np.percentile(ws, 25)), 3), round(float(np.percentile(ws, 75)), 3)]}
    med_w = float(np.median(ws))
    med_pose = (float(np.median([refs[i][1][0] for i in valid])), float(np.median([refs[i][1][1] for i in valid])), 0.0)
    starts = [i for i in range(30, len(rows) - 51, 20) if refs[i] is not None]
    for s in starts:
        for name, kw in variants.items():
            cor = ec.EgoCorridor(**kw)
            for i in range(s - 30, s + 1):
                cor.update(grounds[i], rows[i]["lane_row"], prof, ts[i], motion[i])
            for k in range(1, 51):
                i = s + k
                cor.update(None, None, prof, ts[i], motion[i])
                if k in HORIZONS and refs[i] is not None:
                    w, c = refs[i]
                    e = [abs(a - b) for x in XS for a, b in zip(bounds(cor.width_m, cor.coeffs, x), bounds(w, c, x))]
                    errs[name][k].append(e)
        for k in HORIZONS:
            i = s + k
            if refs[i] is not None:
                w, c = refs[i]
                e = [abs(a - b) for x in XS for a, b in zip(bounds(med_w, (0, 0, 0), x), bounds(w, c, x))]
                errs["virtual_only"][k].append(e)
                e = [abs(a - b) for x in XS for a, b in zip(bounds(med_w, med_pose, x), bounds(w, c, x))]
                errs["virtual_median_pose"][k].append(e)
                w0, c0 = refs[s]
                e = [abs(a - b) for x in XS for a, b in zip(bounds(w0, c0, x), bounds(w, c, x))]
                errs["reference_jitter"][k].append(e)


def stat(lst):
    if not lst:
        return None
    a = np.array(lst)  # columns: L10, R10, L20, R20
    return {"n": len(a),
            "median_10m": round(float(np.median(a[:, :2])), 3), "p90_10m": round(float(np.percentile(a[:, :2], 90)), 3),
            "median_20m": round(float(np.median(a[:, 2:])), 3), "p90_20m": round(float(np.percentile(a[:, 2:], 90)), 3),
            "frac_within_0p5m_20m": round(float((a[:, 2:] <= 0.5).mean()), 3)}


report = {
    "schema": "corridor-dropout-eval-v1",
    "data": "A73 2026-10-04, 4 day sessions x 300 s @10 fps (fastest window), CLRNet desktop_accuracy, session camera profiles "
            "(pitch self-calibrated, height 1.5 m estimate, calibration_valid=false)",
    "yaw_rate": "gyro x axis, sign +1 (corr with -d(bearing)/dt: 0.27/0.41/0.39/0.26)",
    "sessions": summary_sessions,
    "width_all_median_m": round(float(np.median(widths_all)), 3),
    "note": "reference_jitter = error of simply freezing the lane seen at dropout start (same as hold_shape without EMA); "
            "virtual_only = straight lane centred on the car with session-median width",
    "results": {v: {f"{k / 10:.1f}s": stat(errs[v][k]) for k in HORIZONS} for v in errs},
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
for v in errs:
    print(v, {k: (s and (s["median_10m"], s["median_20m"], s["p90_20m"], s["frac_within_0p5m_20m"])) for k, s in report["results"][v].items()})
print("width median", report["width_all_median_m"], summary_sessions)
