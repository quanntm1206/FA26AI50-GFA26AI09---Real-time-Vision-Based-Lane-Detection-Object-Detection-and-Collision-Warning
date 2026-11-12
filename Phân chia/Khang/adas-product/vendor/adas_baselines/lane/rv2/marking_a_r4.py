# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/marking_a_r4.py
"""Round-4 (strip S0/S1 option) stripe-level marking classifier A (adds class mixed = BrokenSolid/SolidBroken). Base: Marking-type classifier A (marking_protocol_v1.json): camera-only, causal, rule-based solid/broken + color + multiplicity.

Inputs at inference: onboard RGB, FT1 lane polylines of the same frame, query side, own causal history. No map/oracle.
Commands:
  sample   --raw RAW_LANES.jsonl --capture ROOT --labels-episodes LABELS.json --out samples.npz   (per-frame strip samples)
  fit      --samples s1.npz s2.npz --gt g1.json g2.json --out params.json        (Town04 train routes only; freezes)
  evaluate --params P --samples S.npz --gt G.json --out metrics.json [--routes r1,r2]
"""
# Vendored by scripts/lane/vendor_rv2.py from di_round4_20261002/marking_a_r4.py (sha256 10a6f83cc1ad29188ae52c0d7412aae6e5f61dd6912917368fa8fb22e3110195).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("di_round4_20261002")  # rv2 vendoring: original artifact location
# rv2 vendoring: sys.path hack removed (package-relative imports)
R4 = json.loads((HERE / "round4_protocol_v1.json").read_text(encoding="utf-8"))
from . import screen_score_v1 as S  # noqa: E402  (lane_wheel_y helpers, Tracker)
from adas_baselines.lane.intrusion import project_image_points_to_ground  # noqa: E402

PROTO = json.loads((HERE.parent / "ct_marking_type_20261002" / "marking_protocol_v2.json").read_text(encoding="utf-8"))
GRID = {"d_paint": [15, 20, 25], "o_solid": [0.6, 0.75, 0.85], "g_solid": [1.0, 1.6], "g_broken": [0.8, 1.2, 1.6, 2.4]}  # round2_protocol_v1 arms.marking
W, H, FOV, CX, CZ, PITCH = 1640, 590, 90.0, 1.5, 1.6, -5.0
F = W / (2 * math.tan(math.radians(FOV) / 2))
XS = np.round(np.arange(5.0, 25.0 + 1e-9, 0.2), 2)
OFFS = np.round(np.arange(-0.45, 0.45 + 1e-9, 0.03), 3)
TRAIN_ROUTES = {"t4road35", "t4road39", "t4road40", "t4road41", "t4road45", "curve", "slope", "straight", "t5road9", "t5road30", "t5road33", "t10road1",
                "t3road3", "t3road65", "t3road67", "t5road45", "t7road21", "t7road62"}
VAL_ROUTES = {"t4road46", "t10road10", "t3road20", "t7road20"}  # round 4


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def project(x, y_right):
    """vehicle ground point (x fwd, y RIGHT, z=0) -> pixel (u, v) for the CARLA onboard rig; None if behind camera."""
    p = math.radians(PITCH)  # -5 deg
    fwd = (math.cos(p), 0.0, math.sin(p))       # pitch down -> forward vector points slightly down
    up = (-math.sin(p), 0.0, math.cos(p))
    d = (x - CX, y_right, -CZ)
    xc = d[0] * fwd[0] + d[2] * fwd[2]
    zc = d[0] * up[0] + d[2] * up[2]
    if xc <= 0.5:
        return None
    return W / 2 + F * d[1] / xc, H / 2 - F * zc / xc


from . import boundary_geometry_v2 as G  # noqa: E402
GEOMETRY_MODE = json.loads((HERE / "geometry_selection_v1.json").read_text(encoding="utf-8"))["selected"]


def _ground(pts):
    g = []
    for p in pts:
        try:
            g.extend(project_image_points_to_ground([tuple(p)], S.v1.CAMERA))
        except Exception:
            pass
    return [(x, -y) for x, y, _ in g]


def lane_ground_fit(pts):
    g = []
    for p in pts:
        try:
            g.extend(project_image_points_to_ground([tuple(p)], S.v1.CAMERA))
        except Exception:
            pass
    g = np.asarray([(x, -y) for x, y, _ in g if 3.0 <= x <= 40.0], float)
    if len(g) < 3 or np.ptp(g[:, 0]) < 1e-6:
        return None
    return np.polyfit(g[:, 0], g[:, 1], 2 if len(g) >= 6 else 1)


def cmd_sample(a):
    labels = json.loads(Path(a.labels_episodes).read_text(encoding="utf-8"))
    raw = {}
    for line in Path(a.raw).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r
    root = Path(a.capture)
    rep = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    paths = {(ep["episode_id"], fr["index"]): (fr["paths"]["onboard"], fr["sha256"]["onboard"]) for ep in rep["episodes"] for fr in ep["frames"]}
    keys, gray_s, yel_s, status = [], [], [], []
    for e in labels["episodes"]:
        tr = S.Tracker(e["side"])
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            r = raw.get(k)
            if r is None:
                continue
            fits = [(lane_ground_fit(l), l) for l in r["lanes"]]
            # r3: wheel-line y from the frozen geometry mode (G2), strip-following polyline from the 3..40 m fit
            ys = [(G.wheel_y(gp, GEOMETRY_MODE), c, gp) for c, l in fits if c is not None for gp in [_ground(l)]]
            ys = [(y, c, gp) for y, c, gp in ys if y is not None]
            y = tr.update([v for v, _, _ in ys], f["timestamp_ns"])
            g = np.full((len(XS), len(OFFS)), np.nan, np.float32)
            yl = np.zeros((len(XS), len(OFFS)), bool)
            st = "ok"
            if y is None:
                st = "IDENTITY_LOST"
            else:
                coef, gpts = next((c, gp) for v, c, gp in ys if v == y)
                gpts = sorted((gx, gy) for gx, gy in gpts if 3.0 <= gx <= 40.0)
                gx_arr = np.array([q[0] for q in gpts]); gy_arr = np.array([q[1] for q in gpts])
                rel, sh = paths[k]
                rel = rel.replace("\\", "/")
                if "/onboard/" not in "/" + rel:
                    raise PermissionError("onboard only")
                p = root / rel
                if sha(p) != sh:
                    raise ValueError(f"hash mismatch {p}")
                bgr = cv2.imread(str(p))
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                for i, x in enumerate(XS):
                    # r4: S0 = quadratic 3..40 m (round 3); S1 = piecewise-linear over the lane's own ground points
                    yc = float(np.polyval(coef, x)) if a.strip == "S0" or len(gx_arr) < 2 else float(np.interp(x, gx_arr, gy_arr))
                    for j, o in enumerate(OFFS):
                        uv = project(float(x), yc + float(o))
                        if uv is None:
                            continue
                        u, v = int(round(uv[0])), int(round(uv[1]))
                        if 0 <= u < W and 0 <= v < H:
                            g[i, j] = gray[v, u]
                            hh, ss, vv = hsv[v, u]
                            yl[i, j] = 15 <= hh <= 35 and ss >= 10  # v2: CARLA yellow paint is pale (S~20)
            keys.append(f"{k[0]}#{k[1]}")
            gray_s.append(g); yel_s.append(yl); status.append(st)
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    np.savez_compressed(out, keys=np.array(keys), gray=np.stack(gray_s), yellow=np.stack(yel_s), status=np.array(status))
    meta = {"raw_sha256": sha(a.raw), "labels_sha256": sha(a.labels_episodes), "capture_report_sha256": sha(root / "capture_report.json"),
            "script_sha256": sha(Path(__file__)), "frames": len(keys)}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(Counter(status))


def run_type(seq, prm):
    """Longitudinal painted/unpainted sequence (step 0.2 m) -> 'solid' | 'broken' | None."""
    seq = np.asarray(seq, bool)
    if not seq.any():
        return None
    frac = seq.mean()
    runs, cur, val = [], 0, None
    for b in seq:
        if b == val:
            cur += 1
        else:
            if val is not None:
                runs.append((val, cur * 0.2))
            val, cur = b, 1
    runs.append((val, cur * 0.2))
    inner = runs[1:-1] if len(runs) > 2 else []
    gaps = [L for v, L in inner if not v]
    longest_gap = max(gaps) if gaps else 0.0
    paint_runs = [L for v, L in runs if v and L >= 0.4]
    if frac >= prm["o_solid"] and longest_gap < prm["g_solid"]:
        return "solid"
    if len(paint_runs) >= 2 and longest_gap >= prm["g_broken"]:
        return "broken"
    return None


def frame_decision(g, yl, st, prm):
    """r3: stripe-level. single -> solid|broken; double -> solid (both solid) | broken (both broken) | mixed."""
    if st != "ok":
        return {"type": None, "reason": st}
    rows = ~np.all(np.isnan(g), axis=1)
    if rows.sum() * 0.2 < 10.0:
        return {"type": None, "reason": "SHORT_EVIDENCE"}
    gg, yy = g[rows], yl[rows]
    ref_cols = np.abs(OFFS) >= 0.30
    ref = np.nanmedian(gg[:, ref_cols], axis=1, keepdims=True)
    diff = np.where(np.isnan(gg), -np.inf, gg - ref)
    paint = diff > prm["d_paint"]
    painted = paint.any(axis=1)
    if not painted.any():
        return {"type": None, "reason": "NO_PAINT"}
    left = np.zeros(len(paint), bool); right = np.zeros(len(paint), bool)
    cl = cr = None; two = 0
    for i, row in enumerate(paint):
        idx = np.flatnonzero(row)
        if not len(idx):
            continue
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        cs = sorted(float(np.mean(OFFS[gr])) for gr in groups)
        pair = next(((cs[k], cs[k + 1]) for k in range(len(cs) - 1) if 0.10 <= cs[k + 1] - cs[k] <= 0.45), None)
        if pair:
            two += 1
            left[i] = right[i] = True
            cl = pair[0] if cl is None else 0.8 * cl + 0.2 * pair[0]
            cr = pair[1] if cr is None else 0.8 * cr + 0.2 * pair[1]
        elif cl is not None and cr is not None and len(cs) == 1:
            if abs(cs[0] - cl) <= abs(cs[0] - cr):
                left[i] = True
            else:
                right[i] = True
    mult = "double" if two >= 0.2 * painted.sum() else "single"  # amend2: a broken stripe is absent in part of the rows
    if mult == "double":
        tl, tr = run_type(left, prm), run_type(right, prm)
        if tl is None or tr is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS", "stripes": [tl, tr]}
        t = tl if tl == tr else "mixed"
    else:
        t = run_type(painted, prm)
        if t is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS"}
    npaint = paint.sum()
    color = "yellow" if npaint and (yy & paint).sum() / npaint >= 0.4 else "white"
    return {"type": t, "multiplicity": mult, "color": color, "frac": float(painted.mean()), "reason": None}


def run_all(samples, prm):
    d = np.load(samples, allow_pickle=False)
    out, hist = {}, {}
    for key, g, yl, st in zip(d["keys"], d["gray"], d["yellow"], d["status"]):
        ep = str(key).rsplit("#", 1)[0]
        fd = frame_decision(g, yl, str(st), prm)
        h = hist.setdefault(ep, deque(maxlen=5))
        h.append(fd)
        votes = Counter(x["type"] for x in h if x["type"])
        if not votes:
            dec = {"type": None, "reason": fd["reason"]}
        else:
            top = votes.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                dec = {"type": None, "reason": "TYPE_CONFLICT"}
            else:
                last = next(x for x in reversed(h) if x["type"] == top[0][0])
                dec = {"type": top[0][0], "multiplicity": last["multiplicity"], "color": last["color"], "reason": None}
        out[str(key)] = dec
    return out


def score(pred, gt, routes=None):
    n = cov = ok = okc = okm = 0
    per = Counter(); hit = Counter()
    for e in gt["episodes"]:
        if routes and e["route"] not in routes:
            continue
        for f in e["frames"]:
            if f["gt"] is None:
                continue
            k = f"{e['episode_id']}#{f['index']}"
            p = pred.get(k, {"type": None})
            n += 1; per[f["gt"]["type"]] += 1
            if p["type"] is None:
                continue
            cov += 1
            if p["type"] == f["gt"]["type"]:
                ok += 1; hit[f["gt"]["type"]] += 1
            okc += p["color"] == f["gt"]["color"]
            okm += p["multiplicity"] == f["gt"]["multiplicity"]
    rec = {c: hit[c] / per[c] if per[c] else None for c in ("solid", "broken", "mixed")}
    return {"frames_gt": n, "coverage": cov / n if n else 0.0, "type_accuracy": ok / cov if cov else 0.0,
            "macro_recall_type": float(np.mean([v for v in rec.values() if v is not None])) if rec else 0.0, "recall": rec,
            "color_accuracy": okc / cov if cov else None, "multiplicity_accuracy": okm / cov if cov else None}


def cmd_fit(a):
    gts = [json.loads(Path(g).read_text(encoding="utf-8")) for g in a.gt]
    if any(m in g["map"] for g in gts for m in ("Town06", "Town11", "Town12", "Town13", "Town15")):
        raise SystemExit("AdditionalMaps unseen candidates are never used for fit")
    grid = GRID
    best = None
    for dp, os_, gs, gb in itertools.product(grid["d_paint"], grid["o_solid"], grid["g_solid"], grid["g_broken"]):
        prm = {"d_paint": dp, "o_solid": os_, "g_solid": gs, "g_broken": gb}
        pred = {}
        for s in a.samples:
            pred.update(run_all(s, prm))
        # pooled macro type recall on TRAIN routes
        allg = {"episodes": [e for g in gts for e in g["episodes"]]}
        s_tr = score(pred, allg, TRAIN_ROUTES)
        key = (s_tr["coverage"] >= 0.90, s_tr["macro_recall_type"] if s_tr["coverage"] >= 0.90 else s_tr["coverage"], s_tr["coverage"])
        if best is None or key > best[0]:
            best = (key, prm, s_tr, score(pred, allg, VAL_ROUTES))
    _, prm, s_tr, s_val = best
    out = Path(a.out)
    if out.exists():
        raise SystemExit("frozen params exist")
    out.write_text(json.dumps({"schema": "quan-marking-a-params-v1", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
                               "params": prm, "train_routes": sorted(TRAIN_ROUTES), "r4_train": s_tr, "r4_val": s_val,
                               "protocol_sha256": sha(HERE / "round4_protocol_v1.json"), "script_sha256": sha(Path(__file__)),
                               "samples_sha256": [sha(s) for s in a.samples], "gt_sha256": [sha(g) for g in a.gt],
                               "unseen_candidates_used": False}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"params": prm, "train": s_tr, "val": s_val}, indent=1))


def cmd_evaluate(a):
    prm = json.loads(Path(a.params).read_text(encoding="utf-8"))
    if prm.get("status") != "frozen":
        raise SystemExit("params not frozen")
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    pred = run_all(a.samples, prm["params"])
    res = {"all": score(pred, gt)}
    for key in ("route", "side", "maneuver"):
        for v in sorted({e[key] for e in gt["episodes"]}):
            res[f"{key}={v}"] = score(pred, {"episodes": [e for e in gt["episodes"] if e[key] == v]})
    reasons = Counter(p["reason"] for p in pred.values() if p["type"] is None)
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-marking-a-metrics-v1", "params_sha256": sha(a.params), "samples_sha256": sha(a.samples),
                             "gt_sha256": sha(a.gt), "strata": res, "unknown_reasons": reasons, "predictions": pred}, indent=0) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in s.items()} for k, s in res.items()}, indent=1)); print(reasons)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    for k in ("--raw", "--capture", "--labels-episodes", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--strip", choices=["S0", "S1"], required=True)
    f = sub.add_parser("fit"); f.add_argument("--samples", nargs="+", required=True); f.add_argument("--gt", nargs="+", required=True); f.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    for k in ("--params", "--samples", "--gt", "--out"):
        e.add_argument(k, required=True)
    a = ap.parse_args()
    {"sample": cmd_sample, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
