# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/bdd_marking.py
"""BDD100K real-image check of the frozen marking classifier C13 (bdd_protocol_v1.json).

Geometry without published intrinsics (flat road, zero roll): the two labelled ego-lane lines give the vanishing row y_vp and,
with an assumed lane width W = 3.6 m, the camera height h = W / (slope_right - slope_left) (slopes du/dy of their near-field
line fits); only the focal length f (px) is assumed. A ground point X metres ahead lies on row y_vp + f*h/X and one lateral
metre there spans (row - y_vp)/h px. The S1-wide strip (x 5..25 m step 0.2, offsets +-0.75 m step 0.03) is sampled around the
LABELLED polyline of each ego boundary (oracle geometry: isolates the type classifier from the lane detector).

  sample   --labels JSON --images DIR --out S.npz --f F [--limit N] [--overlay-dir D]
  evaluate --samples S.npz --out M.json                  (frozen C13, single-image decisions, no temporal vote)
"""
# Vendored by scripts/lane/vendor_rv2.py from dv_bdd_marking_20261003/bdd_marking.py (sha256 9ff5d75563a46aac1abe0de887d17d629322ac8ea71c849bd92e8ec4660af891).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .bdd_stream import iter_images

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("dv_bdd_marking_20261003")  # rv2 vendoring: original artifact location
NX = HERE.parent / "do_marking_v6_20261003"
# rv2 vendoring: sys.path hack removed (package-relative imports)
# rv2 vendoring: sys.path hack removed (package-relative imports)

XS = np.round(np.arange(5.0, 25.0 + 1e-9, 0.2), 2)
OFFS = np.round(np.arange(-0.75, 0.75 + 1e-9, 0.03), 3)
LANE_W = 3.6
KEEP = {"single white", "single yellow", "double white", "double yellow"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def dense(poly):
    """BDD poly2d (types L = vertex, C = cubic control/end point) -> dense (N, 2) polyline."""
    v, t = np.asarray(poly["vertices"], float), poly["types"]
    pts, i = [v[0]], 0
    while i < len(v) - 1:
        if i + 3 < len(v) and t[i + 1] == "C" and t[i + 2] == "C":
            p0, p1, p2, p3 = v[i], v[i + 1], v[i + 2], v[i + 3]
            s = np.linspace(0, 1, 25)[1:, None]
            pts.extend(((1 - s) ** 3) * p0 + 3 * ((1 - s) ** 2) * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3)
            i += 3
        else:
            seg = np.linspace(v[i], v[i + 1], 12)[1:]
            pts.extend(seg)
            i += 1
    return np.asarray(pts)


def imread(p):
    """cv2.imread cannot open non-ASCII Windows paths ('Đồ án')."""
    buf = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def merge_edges(lanes, H):
    """BDD labels the two edges of a painted marking as two polylines; merge pairs (same style/type, near-identical near-field
    fit: bottom u within 40 px, slope within 0.25) into one centre line (mean u over the common y-range)."""
    used, out = set(), []
    fits = [near_fit(ln["pts"], H) for ln in lanes]
    for i, a in enumerate(lanes):
        if i in used:
            continue
        best = None
        for j in range(i + 1, len(lanes)):
            b = lanes[j]
            if j in used or fits[i] is None or fits[j] is None or (a["style"], a["type"]) != (b["style"], b["type"]):
                continue
            du = abs((fits[i][0] - fits[j][0]) * (H - 1) + fits[i][1] - fits[j][1])
            if du < 40 and abs(fits[i][0] - fits[j][0]) < 0.25 and (best is None or du < best[0]):
                best = (du, j)
        if best is None:
            out.append(a)
            continue
        b = lanes[best[1]]
        used.add(best[1])
        lo = max(a["pts"][:, 1].min(), b["pts"][:, 1].min()); hi = min(a["pts"][:, 1].max(), b["pts"][:, 1].max())
        if hi - lo < 20:
            out.append(a)
            continue
        ys = np.linspace(lo, hi, 80)
        def u_at(pts):
            o = np.argsort(pts[:, 1]); yy, uu = pts[o, 1], pts[o, 0]
            yy, k = np.unique(yy, return_index=True)
            return np.interp(ys, yy, uu[k])
        out.append(dict(a, pts=np.stack([(u_at(a["pts"]) + u_at(b["pts"])) / 2, ys], 1), merged=True))
    return out


def lanes_of(im):
    out = []
    for o in im.get("labels", []):
        if o.get("category") != "lane":
            continue
        a = o.get("attributes", {})
        if a.get("laneDirection") != "parallel" or a.get("laneType") not in KEEP:
            continue
        for p in o.get("poly2d", []):
            d = dense(p)
            if len(d) >= 2 and np.ptp(d[:, 1]) >= 20:
                out.append({"pts": d, "style": a["laneStyle"], "type": a["laneType"], "id": o.get("id")})
    return merge_edges(out, 720)


def near_fit(pts, H):
    """Linear fit u = a*y + b on the lower part of a polyline (y >= 55 % of H, else its lowest 40 %)."""
    y, u = pts[:, 1], pts[:, 0]
    m = y >= 0.55 * H
    if m.sum() < 2:
        m = y >= np.percentile(y, 60)
    if m.sum() < 2 or np.ptp(y[m]) < 10:
        return None
    a, b = np.polyfit(y[m], u[m], 1)
    return a, b


def ego_geometry(lanes, W, H):
    """-> dict(left, right, y_vp, h) or None. Ego boundaries = nearest labelled lines left/right of the image centre at the bottom."""
    cands = []
    for ln in lanes:
        if ln["pts"][:, 1].max() < 0.6 * H:
            continue
        fit = near_fit(ln["pts"], H)
        if fit is None:
            continue
        cands.append((fit[0] * (H - 1) + fit[1], fit, ln))
    left = [c for c in cands if c[0] < W / 2 and c[1][0] < 0]
    right = [c for c in cands if c[0] >= W / 2 and c[1][0] > 0]
    if not left or not right:
        return None
    L, R = max(left, key=lambda c: c[0]), min(right, key=lambda c: c[0])
    (a1, b1), (a2, b2) = L[1], R[1]
    if a2 - a1 <= 1e-3:
        return None
    y_vp = (b1 - b2) / (a2 - a1)
    if not (0.25 * H <= y_vp <= 0.65 * H):
        return None
    h = LANE_W / (a2 - a1)
    if not (0.8 <= h <= 2.5):
        return None
    return {"left": L[2], "right": R[2], "y_vp": float(y_vp), "h": float(h)}


def strip(gray, hsv, pts, y_vp, h, f):
    H, W = gray.shape
    rows = y_vp + f * h / XS                                        # (101,)
    order = np.argsort(pts[:, 1])
    ys, us = pts[order, 1], pts[order, 0]
    ys, idx = np.unique(ys, return_index=True)
    us = us[idx]
    inside = (rows >= ys[0]) & (rows <= ys[-1]) & (rows <= H - 1)
    uc = np.where(inside, np.interp(rows, ys, us), np.nan)
    U = uc[:, None] + OFFS[None, :] * ((rows - y_vp) / h)[:, None]
    V = np.broadcast_to(rows[:, None], U.shape)
    ok = np.isfinite(U) & (U >= 0) & (U <= W - 1) & (V >= 0) & (V <= H - 1)
    ui, vi = np.where(ok, np.round(U), 0).astype(int), np.where(ok, np.round(V), 0).astype(int)
    g = np.where(ok, gray[vi, ui].astype(np.float32), np.nan).astype(np.float32)
    hh, ss = hsv[vi, ui, 0], hsv[vi, ui, 1]
    yl = ok & (hh >= 15) & (hh <= 35) & (ss >= 10)
    xs_ok = XS[inside]
    xobs = (float(xs_ok.min()), float(xs_ok.max())) if xs_ok.size else (np.nan, np.nan)
    return g, yl, xobs, U, V, ok


def gt_of(ln):
    mult = "double" if ln["type"].startswith("double") else "single"
    col = "yellow" if "yellow" in ln["type"] else "white"
    if ln["style"] == "dashed" and mult == "double":
        return None                                                  # BrokenBroken vs mixed not distinguishable in BDD labels
    return {"type": "solid" if ln["style"] == "solid" else "broken", "multiplicity": mult, "color": col, "raw": f"{ln['style']} {ln['type']}"}


def cmd_sample(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    keys, grays, yels, xobs, gts, meta = [], [], [], [], [], []
    cnt = Counter()
    for im in iter_images(a.labels, limit=a.limit):
        lanes = lanes_of(im)
        img = None
        cnt["images"] += 1
        if not lanes:
            cnt["no_lane_label"] += 1
            continue
        p = Path(a.images) / im["name"]
        img = imread(p)
        if img is None:
            cnt["missing_image"] += 1
            continue
        H, W = img.shape[:2]
        geo = ego_geometry(lanes, W, H)
        if geo is None:
            cnt["no_ego_geometry"] += 1
            continue
        cnt["ego_geometry_ok"] += 1
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for side in ("left", "right"):
            ln = geo[side]
            gt = gt_of(ln)
            if gt is None:
                cnt["excluded_dashed_double"] += 1
                continue
            g, yl, xo, U, V, ok = strip(gray, hsv, ln["pts"], geo["y_vp"], geo["h"], a.f)
            keys.append(f"{Path(im['name']).stem}__{side}#0")
            grays.append(g); yels.append(yl); xobs.append(xo); gts.append(gt)
            meta.append({"image": im["name"], "side": side, "y_vp": round(geo["y_vp"], 1), "h": round(geo["h"], 3), **im.get("attributes", {})})
            cnt[f"boundary_{gt['type']}_{gt['multiplicity']}"] += 1
            if a.overlay_dir and len(keys) <= 2 * a.overlays:
                ov = img.copy()
                for (u, v) in ln["pts"].astype(int):
                    cv2.circle(ov, (int(u), int(v)), 2, (0, 0, 255), -1)
                m = ok[::5, ::5]
                for u, v in zip(U[::5, ::5][m].astype(int), V[::5, ::5][m].astype(int)):
                    cv2.circle(ov, (int(u), int(v)), 1, (0, 255, 0), -1)
                cv2.line(ov, (0, int(geo["y_vp"])), (W - 1, int(geo["y_vp"])), (255, 0, 0), 1)
                Path(a.overlay_dir).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.overlay_dir) / f"{Path(im['name']).stem}_{side}.jpg"), ov)
    print(dict(cnt), flush=True)
    if not keys:
        raise SystemExit("no samples")
    np.savez_compressed(out, keys=np.array(keys), gray=np.stack(grays), yellow=np.stack(yels), status=np.array(["ok"] * len(keys)),
                        xobs=np.array(xobs, np.float32))
    Path(str(out) + ".meta.json").write_text(json.dumps({"f": a.f, "lane_width_m": LANE_W, "labels_sha256_streamed": None, "counts": cnt,
                                                         "script_sha256": sha(__file__), "gt": gts, "meta": meta}) + "\n", encoding="utf-8")
    print(dict(cnt))


def cmd_evaluate(a):
    from . import c12
    from .c10 import V
    d = np.load(a.samples)
    side = json.loads(Path(a.samples + ".meta.json").read_text(encoding="utf-8"))
    dd = {k: d[k] for k in ("keys", "gray", "yellow", "status", "xobs")}
    dd.update({k + "1": d[k] for k in ("keys", "gray", "yellow", "status", "xobs")})
    data = [("bdd", dd)]
    sel = json.loads((NX / a.selection).read_text(encoding="utf-8"))
    if sel.get("status") != "frozen":
        raise SystemExit("not frozen")
    pred, nveto = c12.EnsEngine(data).run(sel["params"], True)
    eps = []
    for k, gt, m in zip(d["keys"], side["gt"], side["meta"]):
        ep = str(k).rsplit("#", 1)[0]
        eps.append({"episode_id": f"bdd::{ep}", "route": m.get("scene", "?"), "side": m["side"], "timeofday": m.get("timeofday", "?"),
                    "weather": m.get("weather", "?"), "frames": [{"index": 0, "gt": gt}]})
    res = {"all": V.M4.score(pred, {"episodes": eps})}
    for key in ("timeofday", "weather", "side"):
        for v in sorted({e[key] for e in eps}):
            res[f"{key}={v}"] = V.M4.score(pred, {"episodes": [e for e in eps if e[key] == v]})
    for cls in sorted({(f["gt"]["type"], f["gt"]["multiplicity"]) for e in eps for f in e["frames"]}):
        res[f"gt={cls[0]}/{cls[1]}"] = V.M4.score(pred, {"episodes": [e for e in eps if (e["frames"][0]["gt"]["type"], e["frames"][0]["gt"]["multiplicity"]) == cls]})
    conf = Counter()
    for e in eps:
        p = pred.get(f"{e['episode_id']}#0", {"type": None})
        conf[(e["frames"][0]["gt"]["raw"], f"{p['type']}/{p.get('multiplicity')}")] += 1
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-bdd-marking-metrics-v1", "samples_sha256": sha(a.samples), "selection": a.selection,
                             "selection_sha256": sha(NX / a.selection), "vetoed": nveto, "strata": res,
                             "confusion": {f"{k[0]} -> {k[1]}": v for k, v in conf.most_common()},
                             "unknown_reasons": Counter(p["reason"] for p in pred.values() if p["type"] is None)}, indent=1) + "\n", encoding="utf-8")
    for k, v in res.items():
        print(f"{k:28s} n={v['frames_gt']:6d} cov={v['coverage']:.3f} acc={v['type_accuracy']:.3f} mr={v['macro_recall_type']:.3f} rec={ {c: (round(x, 3) if x is not None else None) for c, x in v['recall'].items()} }")
    print("top confusion", conf.most_common(8))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--labels", required=True); s.add_argument("--images", required=True); s.add_argument("--out", required=True)
    s.add_argument("--f", type=float, required=True); s.add_argument("--limit", type=int); s.add_argument("--overlay-dir"); s.add_argument("--overlays", type=int, default=12)
    e = sub.add_parser("evaluate")
    e.add_argument("--samples", required=True); e.add_argument("--out", required=True); e.add_argument("--selection", default="marking_v6_selection_v6.json")
    a = ap.parse_args()
    {"sample": cmd_sample, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
