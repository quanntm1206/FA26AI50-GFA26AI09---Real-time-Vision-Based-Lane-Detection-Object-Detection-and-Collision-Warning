"""H2 (Lane RV3): per-frame latency of the frozen Lane pipeline, stage by stage (dy_rv3_h2_latency_20261003/h2_protocol_v1.json).

Stages timed per frame on Town13x captures (image decode excluded): crossing (ground + G2 + tracker + hold),
marking strip (S1 sampling), marking rule (C4 detector + paint fraction), marking CNN (normalise + 3-model ensemble, CPU).
Detector (CLRNet FT1r4, GPU) timings come from the inference summaries of the same captures; the CNN on GPU is measured
separately from TorchScript exports (--export-ts / rv3_latency_gpu.py).

Usage: PYTHONPATH=src python scripts/lane/rv3_latency.py --out RESULT.json [--frames 1000] [--warmup 50] [--sampler reference|fast]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from adas_baselines.lane.rv2 import arms_score_r4 as A4
from adas_baselines.lane.rv2 import c10
from adas_baselines.lane.rv2 import marking_cnn_v5 as C
from adas_baselines.lane.rv2 import marking_v5 as V
from adas_baselines.lane.rv2.paths import artifacts_root

M4 = V.M4
TAGS = ["ClearNoon_r24", "ClearNoon_r265", "WetCloudySunset_r26", "WetCloudySunset_r1132"]
OFFS_W = np.round(np.arange(-0.75, 0.75 + 1e-9, 0.03), 3)


def pct(v, q):
    return float(np.percentile(np.asarray(v), q))


# ------------------------------------------------------------------ strip sampling (S1 wide), reference = marking_v5.cmd_sample
def strip_reference(gray, hsv, lanes, tracker, ts):
    cands = []
    for lane in lanes:
        c = M4.lane_ground_fit(lane)
        if c is None:
            continue
        gp = M4._ground(lane)
        y = M4.G.wheel_y(gp, M4.GEOMETRY_MODE)
        if y is None:
            continue
        xs = [q[0] for q in gp if 3.0 <= q[0] <= 40.0]
        cands.append((y, c, (min(xs), max(xs)) if xs else (np.nan, np.nan), sorted(q for q in gp if 3.0 <= q[0] <= 40.0)))
    y = tracker.update([v for v, _, _, _ in cands], ts)
    g = np.full((len(M4.XS), len(OFFS_W)), np.nan, np.float32)
    yl = np.zeros((len(M4.XS), len(OFFS_W)), bool)
    if y is None:
        return g, yl, "IDENTITY_LOST", (np.nan, np.nan)
    coef, xr, gpts = next((c, q, gp) for v, c, q, gp in cands if v == y)
    gx = np.array([q[0] for q in gpts]); gy = np.array([q[1] for q in gpts])
    for i, x in enumerate(M4.XS):
        yc = float(np.polyval(coef, x)) if len(gx) < 2 else float(np.interp(x, gx, gy))
        for j, o in enumerate(OFFS_W):
            uv = M4.project(float(x), yc + float(o))
            if uv is None:
                continue
            u, v = int(round(uv[0])), int(round(uv[1]))
            if 0 <= u < M4.W and 0 <= v < M4.H:
                g[i, j] = gray[v, u]
                hh, ss, _ = hsv[v, u]
                yl[i, j] = 15 <= hh <= 35 and ss >= 10
    return g, yl, "ok", xr


def project_vec(x, y):
    """Vectorised M4.project (same arithmetic)."""
    p = math.radians(M4.PITCH)
    fwd0, fwd2 = math.cos(p), math.sin(p)
    up0, up2 = -math.sin(p), math.cos(p)
    d0, d2 = x - M4.CX, -M4.CZ
    xc = d0 * fwd0 + d2 * fwd2
    zc = d0 * up0 + d2 * up2
    ok = xc > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        u = M4.W / 2 + M4.F * y / xc
        v = M4.H / 2 - M4.F * zc / xc
    return u, v, ok


def strip_fast(gray, hsv, lanes, tracker, ts):
    """Same output as strip_reference; the 101x51 projection + lookups are vectorised."""
    cands = []
    for lane in lanes:
        c = M4.lane_ground_fit(lane)
        if c is None:
            continue
        gp = M4._ground(lane)
        y = M4.G.wheel_y(gp, M4.GEOMETRY_MODE)
        if y is None:
            continue
        xs = [q[0] for q in gp if 3.0 <= q[0] <= 40.0]
        cands.append((y, c, (min(xs), max(xs)) if xs else (np.nan, np.nan), sorted(q for q in gp if 3.0 <= q[0] <= 40.0)))
    y = tracker.update([v for v, _, _, _ in cands], ts)
    shape = (len(M4.XS), len(OFFS_W))
    if y is None:
        return np.full(shape, np.nan, np.float32), np.zeros(shape, bool), "IDENTITY_LOST", (np.nan, np.nan)
    coef, xr, gpts = next((c, q, gp) for v, c, q, gp in cands if v == y)
    gx = np.array([q[0] for q in gpts]); gy = np.array([q[1] for q in gpts])
    xs = M4.XS.astype(float)
    yc = np.polyval(coef, xs) if len(gx) < 2 else np.interp(xs, gx, gy)
    X = np.broadcast_to(xs[:, None], shape)
    Y = yc[:, None] + OFFS_W[None, :]
    u, v, ok = project_vec(X, Y)
    ui = np.where(ok, np.round(u), -1).astype(np.int64)
    vi = np.where(ok, np.round(v), -1).astype(np.int64)
    inside = ok & (ui >= 0) & (ui < M4.W) & (vi >= 0) & (vi < M4.H)
    g = np.full(shape, np.nan, np.float32)
    g[inside] = gray[vi[inside], ui[inside]]
    hh = hsv[vi[inside], ui[inside], 0]; ss = hsv[vi[inside], ui[inside], 1]
    yl = np.zeros(shape, bool)
    yl[inside] = (hh >= 15) & (hh <= 35) & (ss >= 10)
    return g, yl, "ok", xr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--sampler", choices=["reference", "fast"], default="reference")
    ap.add_argument("--rule", choices=["reference", "fast"], default="reference")
    ap.add_argument("--export-ts", help="directory to write TorchScript exports of the 3 C13 CNNs (for the GPU timing)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    root = artifacts_root()
    s13 = root / "du_town13x_oneshot_20261003"
    sel = json.loads((root / "do_marking_v6_20261003/marking_v6_selection_v6.json").read_text(encoding="utf-8"))
    prm = sel["params"]
    models = [C.load_model(m["model"]) for m in prm["models"]]
    if a.export_ts:
        d = Path(a.export_ts); d.mkdir(parents=True, exist_ok=True)
        ex = torch.zeros(1, 2, len(M4.XS), len(OFFS_W))
        for i, m in enumerate(models):
            torch.jit.trace(m, ex).save(str(d / f"c13_seed{i}.pt"))
    prof = A4.load(root / "di_round4_20261002/profile_FT1r4_frozen_v1.json")
    labels = A4.load(s13 / "labels_town13x_eval.json")
    raw = {}
    for line in (s13 / "merged/town13x/raw_lanes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r["lanes"]
    frozen = {}
    for t in TAGS:
        z = np.load(s13 / f"s6_town13x_{t}.npz")
        for k, gg in zip(z["keys"], z["gray"]):
            frozen[f"{t}::{k}"] = gg
    from adas_baselines.lane.rv3.fast_marking import decide_and_paint, strip_s1_fast
    sampler = strip_reference if a.sampler == "reference" else strip_s1_fast
    times = {k: [] for k in ("crossing", "strip", "rule", "cnn", "decode")}
    n_total = a.frames + a.warmup
    n, mismatches, compared = 0, 0, 0
    for e in labels["episodes"]:
        tag = e["episode_id"].split("::")[0]
        if tag not in TAGS:
            continue
        ep = e["episode_id"].split("::")[1]
        trc, trm, hold = A4.S.Tracker(e["side"]), M4.S.Tracker(e["side"]), A4.CrossingHold()
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            if k not in raw:
                continue
            lanes, ts = raw[k], f["timestamp_ns"]
            t0 = time.perf_counter()
            img = cv2.imread(str(Path(f"E:/lane_rv2_v3/test_town13x_{tag}") / ep / "onboard" / f"{f['index']:03d}.png"))
            t1 = time.perf_counter()
            ys = A4.G.candidates([A4.ground(l) for l in lanes], A4.GEOMETRY_MODE)
            y = trc.update(ys, ts)
            hold.step(None if y is None else A4.S.feature_of(y, e["side"]), ts, prof["threshold_m"])
            t2 = time.perf_counter()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            g, yl, st, xr = sampler(gray, hsv, lanes, trm, ts)
            t3 = time.perf_counter()
            if st == "ok":
                if a.rule == "fast":
                    decide_and_paint(g, yl, st, float(xr[1]), prm["c4"])
                else:
                    V.frame_decision_c2(g, yl, st, float(xr[1]), prm["c4"], track=True)
                    c10.paint_fraction(g, float(xr[1]), prm["c4"])
            t4 = time.perf_counter()
            if st == "ok":
                x = torch.from_numpy(C.normalise(g, float(xr[1]))[None])
                with torch.no_grad():
                    p = sum(torch.softmax(m(x), 1) for m in models) / len(models)
                float(p.max())
            t5 = time.perf_counter()
            fk = f"{tag}::{ep}#{f['index']}"
            if fk in frozen:
                compared += 1
                ref = frozen[fk]
                if not np.array_equal(np.isnan(ref), np.isnan(g)) or not np.allclose(np.nan_to_num(ref), np.nan_to_num(g)):
                    mismatches += 1
            n += 1
            if n > a.warmup:
                for key, dt in (("decode", t1 - t0), ("crossing", t2 - t1), ("strip", t3 - t2), ("rule", t4 - t3), ("cnn", t5 - t4)):
                    times[key].append(dt * 1000)
            if n >= n_total:
                break
        if n >= n_total:
            break
    det = []
    for t in TAGS:
        det.append(json.loads((s13 / f"ft_clrnet/town13x_{t}/summary.json").read_text(encoding="utf-8"))["runtime_ms"])
    stats = {k: {"p50": round(pct(v, 50), 3), "p95": round(pct(v, 95), 3), "mean": round(float(np.mean(v)), 3), "n": len(v)} for k, v in times.items()}
    det_p95 = max(d["p95"] for d in det)
    cpu_total = sum(stats[k]["p95"] for k in ("crossing", "strip", "rule", "cnn"))
    res = {"schema": "quan-lane-rv3-latency-v1", "sampler": a.sampler, "rule": a.rule, "stages_ms": stats,
           "detector_gpu_ms": {"per_run": det, "p95_max": det_p95, "p50_median": float(np.median([d["p50"] for d in det]))},
           "strip_check": {"compared_frames": compared, "mismatches": mismatches},
           "conservative_total_p95_ms_cnn_on_cpu": round(det_p95 + cpu_total, 2),
           "hardware": {"cpu": platform.processor(), "machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__,
                        "torch_threads": torch.get_num_threads()}}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k != "detector_gpu_ms"}, indent=1))
    print("detector p95 max", det_p95)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
