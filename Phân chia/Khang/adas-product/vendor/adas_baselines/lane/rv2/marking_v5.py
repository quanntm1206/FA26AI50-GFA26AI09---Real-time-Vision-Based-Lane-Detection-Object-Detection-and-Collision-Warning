# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/marking_v5.py
"""Marking classifier v5 (marking_v5_protocol_v1.json): candidates C0 (round-4 S0), C1 (observed rows only), C2 (C1 + noise-
adaptive bar-shaped stripe detector with a relative second-stripe test). Camera-only, causal (5-frame vote as before).

  sample   --raw RAW --capture ROOT --labels-episodes LABELS --out S.npz        (S0 strip + observed lane x-range)
  fit      --pairs TAG=S.npz=GT.json ... --out selection.json [--workers N]     (development only)
  evaluate --selection SEL --pairs TAG=S.npz=GT.json ... --out metrics.json     (frozen selection)
"""
# Vendored by scripts/lane/vendor_rv2.py from dl_marking_v5_20261003/marking_v5.py (sha256 efbaa66ef4d57c2e043d5b142d48daaf4254c8bd9cd3996191fc62943e8a0e93).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("dl_marking_v5_20261003")  # rv2 vendoring: original artifact location
R4 = HERE.parent / "di_round4_20261002"
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import marking_a_r4 as M4  # noqa: E402  (projection, ground fit, tracker, r3/r4 frame_decision, run_type, score)

PROTO_PATH = HERE / "marking_v5_protocol_v1.json"
PROTO = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
XS, OFFS = M4.XS, M4.OFFS
VAL_ROUTES = set(PROTO["split"]["validation_routes"])
UNSEEN_MAPS = ("Town12", "Town01", "Town02", "Town11", "Town13", "Town06")
SIDE = 3            # 0.09 m of samples on each side of a stripe for the bar test
W_MAX = 0.24        # m


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ sampling (S0 strip + observed lane range)
def cmd_sample(a):
    labels = json.loads(Path(a.labels_episodes).read_text(encoding="utf-8"))
    raw = {}
    for line in Path(a.raw).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r
    root = Path(a.capture)
    rep = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    paths = {(ep["episode_id"], fr["index"]): (fr["paths"]["onboard"], fr["sha256"]["onboard"]) for ep in rep["episodes"] for fr in ep["frames"]}
    offs = OFFS if a.half == 0.45 else np.round(np.arange(-a.half, a.half + 1e-9, 0.03), 3)
    keys, gray_s, yel_s, status, xobs = [], [], [], [], []
    for e in labels["episodes"]:
        if e.get("status", "captured") != "captured":
            continue
        tr = M4.S.Tracker(e["side"])
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            r = raw.get(k)
            if r is None:
                continue
            cands = []
            for lane in r["lanes"]:
                c = M4.lane_ground_fit(lane)
                if c is None:
                    continue
                gp = M4._ground(lane)
                y = M4.G.wheel_y(gp, M4.GEOMETRY_MODE)
                if y is None:
                    continue
                xs = [q[0] for q in gp if 3.0 <= q[0] <= 40.0]
                cands.append((y, c, (min(xs), max(xs)) if xs else (np.nan, np.nan), sorted(q for q in gp if 3.0 <= q[0] <= 40.0)))
            y = tr.update([v for v, _, _, _ in cands], f["timestamp_ns"])
            g = np.full((len(XS), len(offs)), np.nan, np.float32)
            yl = np.zeros((len(XS), len(offs)), bool)
            st, xr = "ok", (np.nan, np.nan)
            if y is None:
                st = "IDENTITY_LOST"
            else:
                coef, xr, gpts = next((c, q, gp) for v, c, q, gp in cands if v == y)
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
                    # S0 = quadratic 3..40 m fit; S1 (amend1) = piecewise-linear through the lane's own ground points
                    yc = float(np.polyval(coef, x)) if a.strip == "S0" or len(gx_arr) < 2 else float(np.interp(x, gx_arr, gy_arr))
                    for j, o in enumerate(offs):
                        uv = M4.project(float(x), yc + float(o))
                        if uv is None:
                            continue
                        u, v = int(round(uv[0])), int(round(uv[1]))
                        if 0 <= u < M4.W and 0 <= v < M4.H:
                            g[i, j] = gray[v, u]
                            hh, ss, _ = hsv[v, u]
                            yl[i, j] = 15 <= hh <= 35 and ss >= 10
            keys.append(f"{k[0]}#{k[1]}")
            gray_s.append(g); yel_s.append(yl); status.append(st); xobs.append(xr)
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    np.savez_compressed(out, keys=np.array(keys), gray=np.stack(gray_s), yellow=np.stack(yel_s), status=np.array(status),
                        xobs=np.array(xobs, np.float32), offs=offs)
    Path(str(out) + ".meta.json").write_text(json.dumps({"strip": a.strip, "half_width_m": a.half,
                                                         "raw_sha256": sha(a.raw), "labels_sha256": sha(a.labels_episodes),
                                                         "capture_report_sha256": sha(root / "capture_report.json"),
                                                         "script_sha256": sha(Path(__file__)), "frames": len(keys)}, indent=1) + "\n", encoding="utf-8")
    print(Counter(status))


# ------------------------------------------------------------------ C2 stripe detector
def detect_row(v, prm):
    """-> list of (contrast, centre_m, i0, i1) bar-shaped stripes in one lateral row, or None if the row has no evidence."""
    valid = ~np.isnan(v)
    if valid.sum() < 0.6 * len(v):
        return None
    vv = v[valid]
    bg = float(np.median(vv))
    noise = max(1.4826 * float(np.median(np.abs(vv - bg))), 1.0)
    thr = max(prm["t_min"], prm["k"] * noise)
    above = np.zeros(len(v), bool)
    above[valid] = (vv - bg) > thr
    if not above.any():
        return []
    idx = np.flatnonzero(above)
    out = []
    n = len(v)
    for gidx in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        i0, i1 = int(gidx[0]), int(gidx[-1])
        if i0 == 0 or i1 == n - 1:
            continue                                    # touches the strip edge: cannot verify a bar (curb / sidewalk)
        if (i1 - i0 + 1) * 0.03 > W_MAX + 1e-9:
            continue
        seg = v[i0:i1 + 1]
        peak = float(np.nanmax(seg))
        contrast = peak - bg
        left, right = v[max(0, i0 - SIDE):i0], v[i1 + 1:min(n, i1 + 1 + SIDE)]
        if np.isnan(left).all() or np.isnan(right).all():
            continue
        lim = peak - 0.5 * contrast
        if np.nanmean(left) >= lim or np.nanmean(right) >= lim:
            continue                                    # not bar-shaped: a step edge (curb) or a wide bright area
        w = np.clip(np.nan_to_num(seg - bg), 0, None)
        centre = float(np.sum(OFFS[i0:i1 + 1] * w) / np.sum(w)) if np.sum(w) > 0 else float(np.mean(OFFS[i0:i1 + 1]))
        out.append((contrast, centre, i0, i1))
    return out


HALF = len(OFFS) // 2   # 15 columns = 0.45 m


def run_type_v5(seq, prm):
    """amend2 (C5): 'broken' needs >= n_gaps inner gaps of >= g_broken (dev: 99.5% of true broken frames have >= 2,
    misread worn solids mostly exactly one); a single isolated gap does not break a 'solid'. Without n_gaps -> r3/r4 rule."""
    if "n_gaps" not in prm:
        return M4.run_type(seq, prm)
    seq = np.asarray(seq, bool)
    if not seq.any():
        return None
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
    long_gaps = [L for L in gaps if L >= prm["g_broken"]]
    paint_runs = [L for v, L in runs if v and L >= 0.4]
    if len(long_gaps) >= prm["n_gaps"] and len(paint_runs) >= 2:
        return "broken"
    rest = sorted(gaps)[:-1] if len(long_gaps) == 1 else gaps          # tolerate one isolated gap
    if seq.mean() >= prm["o_solid"] and max(rest, default=0.0) < prm["g_solid"]:
        return "solid"
    return None


def frame_decision_c2(g, yl, st, x_max, prm, track=False):
    """C2 on a +-0.45 m strip. A wider strip (amend1 S1, 51 columns) is read through a 31-column window: fixed at the centre
    (C3) or re-centred row by row on the stripe, at most one column per row, drift <= 0.30 m (C4, track=True)."""
    if st != "ok":
        return {"type": None, "reason": st}
    n_rows = len(XS)
    mid = g.shape[1] // 2
    c = mid
    c_lo, c_hi = (max(HALF, mid - 10), min(g.shape[1] - 1 - HALF, mid + 10)) if track else (mid, mid)
    painted = np.zeros(n_rows, bool)
    evidence = np.zeros(n_rows, bool)
    left = np.zeros(n_rows, bool)
    right = np.zeros(n_rows, bool)
    two = 0
    cl = cr = None
    ypx = npx = 0
    for i, x in enumerate(XS):
        if not np.isfinite(x_max) or x > x_max:
            continue
        w0 = c - HALF
        stripes = detect_row(g[i, w0:w0 + 2 * HALF + 1], prm)
        if stripes is None:
            continue
        evidence[i] = True
        if not stripes:
            continue
        shift = (c - mid) * 0.03                       # window offset -> strip coordinates
        main = max(stripes, key=lambda s: s[0])
        painted[i] = True
        ypx += int(yl[i, w0 + main[2]:w0 + main[3] + 1].sum()); npx += main[3] - main[2] + 1
        second = [s for s in stripes if s is not main and s[0] >= prm["rho"] * main[0] and 0.10 <= abs(s[1] - main[1]) <= 0.45]
        target = main[1]
        if second:
            s2 = max(second, key=lambda s: s[0])
            target = 0.5 * (main[1] + s2[1])
            a, b = sorted((main[1] + shift, s2[1] + shift))
            two += 1
            left[i] = right[i] = True
            cl = a if cl is None else 0.8 * cl + 0.2 * a
            cr = b if cr is None else 0.8 * cr + 0.2 * b
        elif cl is not None and cr is not None:
            if abs(main[1] + shift - cl) <= abs(main[1] + shift - cr):
                left[i] = True
            else:
                right[i] = True
        if track:
            c = int(np.clip(c + np.clip(round(target / 0.03), -1, 1), c_lo, c_hi))
    if evidence.sum() * 0.2 < 10.0:
        return {"type": None, "reason": "SHORT_EVIDENCE"}
    if not painted.any():
        return {"type": None, "reason": "NO_PAINT"}
    ev = evidence                                       # only rows with evidence enter the longitudinal pattern
    mult = "double" if two >= prm["double_frac"] * painted.sum() else "single"
    if mult == "double":
        tl, tr = run_type_v5(left[ev], prm), run_type_v5(right[ev], prm)
        if tl is None or tr is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS"}
        t = tl if tl == tr else "mixed"
    else:
        t = run_type_v5(painted[ev], prm)
        if t is None:
            return {"type": None, "reason": "TYPE_AMBIGUOUS"}
    color = "yellow" if npx and ypx / npx >= 0.4 else "white"
    return {"type": t, "multiplicity": mult, "color": color, "frac": float(painted[ev].mean()), "reason": None}


def frame_decision(cand, g, yl, st, x_max, prm):
    if cand == "C0":
        return M4.frame_decision(g, yl, st, prm)
    if cand == "C1":
        g2 = g.copy()
        if np.isfinite(x_max):
            g2[XS > x_max] = np.nan
        else:
            g2[:] = np.nan
        return M4.frame_decision(g2, yl, st, prm)
    return frame_decision_c2(g, yl, st, x_max, prm, track=(cand in ("C4", "C5")))


S1_CANDS = ("C3", "C4", "C5")   # amend1: read the S1 wide strip (s6_*)


def run_all(data, cand, prm):
    """data: list of (tag, npz dict). Same causal 5-frame majority vote as rounds 3-4."""
    if cand in ("C6", "C7"):                           # amend2/3: learned classifier (marking_cnn_v5.py); C7 = C4-gated multiplicity
        from . import marking_cnn_v5
        return marking_cnn_v5.run_c6(data, dict(prm, gate_multiplicity=(cand == "C7")))
    out = {}
    sfx = "1" if cand in S1_CANDS else ""
    for tag, d in data:
        hist = {}
        for key, g, yl, st, xo in zip(d["keys"], d["gray" + sfx], d["yellow" + sfx], d["status" + sfx], d["xobs" + sfx]):
            ep = str(key).rsplit("#", 1)[0]
            fd = frame_decision(cand, g, yl, str(st), float(xo[1]), prm)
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
            out[f"{tag}::{key}"] = dec
    return out


def load_pairs(pairs):
    data, eps, meta = [], [], []
    for p in pairs:
        parts = p.split("=")                            # TAG=S0.npz=GT.json  or  TAG=S0.npz=S1.npz=GT.json (amend1)
        tag, s, g = parts[0], parts[1], parts[-1]
        d = np.load(s, allow_pickle=False)
        dd = {k: d[k] for k in ("keys", "gray", "yellow", "status", "xobs")}
        m = {"tag": tag, "samples_sha256": sha(s), "gt_sha256": sha(g)}
        if len(parts) == 4:
            d1 = np.load(parts[2], allow_pickle=False)
            if not np.array_equal(d1["keys"], dd["keys"]) or not np.array_equal(d1["status"], dd["status"]):
                raise ValueError(f"S0/S1 samples disagree for {tag}")
            dd.update({k + "1": d1[k] for k in ("keys", "gray", "yellow", "status", "xobs")})
            m["samples_s1_sha256"] = sha(parts[2])
        data.append((tag, dd))
        gt = json.loads(Path(g).read_text(encoding="utf-8"))
        for e in gt["episodes"]:
            e = dict(e)
            e["episode_id"] = f"{tag}::{e['episode_id']}"
            eps.append(e)
        m["gt_map"] = gt.get("map")
        meta.append(m)
    return data, {"episodes": eps}, meta


def grid_points(cand):
    if cand == "C5":                                   # amend2: C2 grid x n_gaps
        gr = dict(PROTO["grids"]["C2"], n_gaps=[2])
    else:
        gr = PROTO["grids"]["C2" if cand in ("C2", "C3", "C4") else "C0_C1"]   # amend1: C3/C4 reuse the C2 grid
    keys = list(gr)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(gr[k] for k in keys))]


_DATA = _GT = None


def _init(pairs):
    global _DATA, _GT
    _DATA, _GT, _ = load_pairs(pairs)


def _score_point(job):
    cand, prm = job
    pred = run_all(_DATA, cand, prm)
    tr = {"episodes": [e for e in _GT["episodes"] if e["route"] not in VAL_ROUTES]}
    va = {"episodes": [e for e in _GT["episodes"] if e["route"] in VAL_ROUTES]}
    return cand, prm, M4.score(pred, tr), M4.score(pred, va)


def cmd_fit(a):
    import multiprocessing as mp
    _, gt, meta = load_pairs(a.pairs)
    if any(m["gt_map"] and m["gt_map"].startswith(UNSEEN_MAPS) for m in meta):
        raise SystemExit("unseen candidate maps are never used for fit")
    cands = tuple(a.candidates.split(","))
    if any(c in S1_CANDS for c in cands) and not all(m.get("samples_s1_sha256") for m in meta):
        raise SystemExit("C3/C4 need TAG=S0.npz=S1.npz=GT.json pairs")
    jobs = [(c, p) for c in cands for p in grid_points(c)]
    with mp.Pool(a.workers, initializer=_init, initargs=(a.pairs,)) as pool:
        res = pool.map(_score_point, jobs, chunksize=1)
    per_cand = {}
    for cand in cands:
        rows = [r for r in res if r[0] == cand]
        ok = [r for r in rows if r[2]["coverage"] >= 0.90]
        pool_rows = ok or rows
        best = max(pool_rows, key=lambda r: (r[2]["macro_recall_type"] if ok else r[2]["coverage"], r[2]["coverage"]))
        per_cand[cand] = {"params": best[1], "train": best[2], "val": best[3], "train_coverage_gate_met": bool(ok)}
    elig = [c for c in per_cand if per_cand[c]["val"]["coverage"] >= 0.90]
    pool_c = elig or list(per_cand)
    top = max(per_cand[c]["val"]["macro_recall_type"] for c in pool_c)
    tied = [c for c in pool_c if top - per_cand[c]["val"]["macro_recall_type"] <= 0.01]
    tied.sort(key=lambda c: (-(per_cand[c]["val"]["multiplicity_accuracy"] or 0), -per_cand[c]["val"]["coverage"]))
    amend = HERE / "marking_v5_protocol_v1_amend1.json"
    sel = {"schema": "quan-marking-v5-selection-v2" if any(c in S1_CANDS for c in cands) else "quan-marking-v5-selection-v1", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "params": per_cand[tied[0]]["params"], "per_candidate": per_cand,
           "validation_coverage_gate_met": bool(elig), "inputs": meta, "protocol_sha256": sha(PROTO_PATH), "candidates": list(cands),
           "amendment_sha256": sha(amend) if any(c in S1_CANDS for c in cands) else None,
           "script_sha256": sha(Path(__file__)), "marking_a_r4_sha256": sha(R4 / "marking_a_r4.py"), "n_grid_points": len(jobs)}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    for c, v in per_cand.items():
        print(c, v["params"], "TRAIN", {k: round(x, 3) for k, x in v["train"].items() if isinstance(x, float)},
              "VAL", {k: round(x, 3) for k, x in v["val"].items() if isinstance(x, float)}, "val recall", v["val"]["recall"])
    print("SELECTED", sel["selected"])


def cmd_evaluate(a):
    sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    if sel.get("status") != "frozen":
        raise SystemExit("selection not frozen")
    data, gt, meta = load_pairs(a.pairs)
    pred = run_all(data, sel["selected"], sel["params"])
    res = {"all": M4.score(pred, gt)}
    for key in ("route", "side"):
        for v in sorted({e[key] for e in gt["episodes"]}):
            res[f"{key}={v}"] = M4.score(pred, {"episodes": [e for e in gt["episodes"] if e[key] == v]})
    reasons = Counter(p["reason"] for p in pred.values() if p["type"] is None)
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-marking-v5-metrics-v1", "selection_sha256": sha(a.selection), "inputs": meta,
                             "strata": res, "unknown_reasons": reasons, "predictions": pred}, indent=0) + "\n", encoding="utf-8")
    for k, v in res.items():
        print(f"{k:18s} n={v['frames_gt']:5d} cov={v['coverage']:.3f} acc={v['type_accuracy']:.3f} rec={ {c: (round(x, 3) if x is not None else None) for c, x in v['recall'].items()} } "
              f"color={v['color_accuracy'] and round(v['color_accuracy'], 3)} mult={v['multiplicity_accuracy'] and round(v['multiplicity_accuracy'], 3)}")
    print(reasons)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    for k in ("--raw", "--capture", "--labels-episodes", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--strip", choices=["S0", "S1"], default="S0"); s.add_argument("--half", type=float, default=0.45)
    f = sub.add_parser("fit"); f.add_argument("--pairs", nargs="+", required=True); f.add_argument("--out", required=True)
    f.add_argument("--workers", type=int, default=6); f.add_argument("--candidates", default="C0,C1,C2")
    e = sub.add_parser("evaluate"); e.add_argument("--selection", required=True); e.add_argument("--pairs", nargs="+", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"sample": cmd_sample, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
