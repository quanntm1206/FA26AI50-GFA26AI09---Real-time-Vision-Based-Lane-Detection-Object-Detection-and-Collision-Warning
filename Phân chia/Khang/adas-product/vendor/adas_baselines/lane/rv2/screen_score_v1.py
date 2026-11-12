# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/screen_score_v1.py
"""Score raw decoded lanes of the six frozen models per screen_protocol_v1.json (Windows python, repo src on path).

Commands:
  score   --raw DIR/raw_lanes.jsonl --model NAME --out metrics_NAME.json
  rank    --metrics m1.json m2.json ... --out ranking.json
  overlay --raw-root SMOKE_ROOT --episode EID --index I --out sheet.jpg
"""
# Vendored by scripts/lane/vendor_rv2.py from cq_lane6_screen_20261002/screen_score_v1.py (sha256 4220f2227f948eae0067fe43401ea0e858c2974850dc6e6c034ec2d680ee04a8).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("cq_lane6_screen_20261002")  # rv2 vendoring: original artifact location
PIPE = HERE.parent / "ch_near_wheel_pipeline_20261002"
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import predictor_ch as v1  # noqa: E402  (CameraProfile, scorer; UFLD not instantiated)
from adas_baselines.lane.intrusion import project_image_points_to_ground  # noqa: E402

PROTO = json.loads((HERE / "screen_protocol_v1.json").read_text(encoding="utf-8"))
WHEEL_X, CONTACT_Y, X_MIN, X_MAX, VIS_TOL = 1.25, 0.715, 3.0, 40.0, 0.30
GATE0, GATE_RATE, MAX_COAST_NS = 0.40, 0.50, 1_500_000_000


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lane_wheel_y(pts) -> float | None:
    g = []
    for p in pts:
        try:
            g.extend(project_image_points_to_ground([tuple(p)], v1.CAMERA))
        except Exception:
            pass
    g = np.asarray([(x, -y) for x, y, _ in g if X_MIN <= x <= X_MAX], float)  # repo y LEFT+ -> RIGHT+
    if len(g) < 3 or np.ptp(g[:, 0]) < 1e-6:
        return None
    coef = np.polyfit(g[:, 0], g[:, 1], 2 if len(g) >= 6 else 1)
    return float(np.polyval(coef, WHEEL_X))


class Tracker:
    """predictor_v2 tracker with model-agnostic init (nearest candidate on the query side)."""

    def __init__(self, side):
        self.side, self.value, self.t_last = side, None, None

    def update(self, ys, ts):
        if self.value is None:
            side_c = [y for y in ys if (y > 0 if self.side == "right" else y < 0)]
            if side_c:
                self.value, self.t_last = min(side_c, key=abs), ts
                return self.value
            return None
        if not ys:
            return None
        best = min(ys, key=lambda y: abs(y - self.value))
        if abs(best - self.value) <= GATE0 + GATE_RATE * (ts - self.t_last) / 1e9:
            self.value, self.t_last = best, ts
            return best
        return None


def feature_of(y, side):
    s = 1.0 if side == "right" else -1.0
    return (CONTACT_Y * s - y) * s


def load_labels():
    p = Path(PROTO["data"]["labels"])
    if sha(p) != PROTO["data"]["labels_sha256"]:
        raise ValueError("labels hash mismatch")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_score(a):
    labels = load_labels()
    raw = {}
    for line in Path(a.raw).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r
    summ = json.loads((Path(a.raw).parent / "summary.json").read_text(encoding="utf-8"))
    if summ["raw_lanes_sha256"] != sha(a.raw) or summ["model"] != a.model:
        raise ValueError("raw summary mismatch")
    cands, feats = {}, {}
    for e in labels["episodes"]:
        tr = Tracker(e["side"])
        for f in e["frames"]:
            r = raw[(e["episode_id"], f["index"])]
            ys = [y for y in (lane_wheel_y(l) for l in r["lanes"]) if y is not None]
            cands[(e["episode_id"], f["index"])] = ys
            y = tr.update(ys, f["timestamp_ns"])
            feats[(e["episode_id"], f["index"])] = None if y is None else feature_of(y, e["side"])

    def vis(filter_ep, filter_fr):
        n = hit = 0
        for e in labels["episodes"]:
            if not filter_ep(e):
                continue
            for f in e["frames"]:
                if f["label"] == "unknown" or f.get("boundary_y_m") is None or not filter_fr(f):
                    continue
                n += 1
                hit += any(abs(y - f["boundary_y_m"]) <= VIS_TOL for y in cands[(e["episode_id"], f["index"])])
        return {"frames": n, "visible": hit, "rate": hit / n if n else None}

    allf = lambda e: True
    m1 = {"all": vis(allf, lambda f: True), "crossed": vis(allf, lambda f: f["label"] == "crossed"),
          "not_crossed": vis(allf, lambda f: f["label"] == "not_crossed")}
    for s in ("left", "right"):
        m1[f"side={s}"] = vis(lambda e, s=s: e["side"] == s, lambda f: True)
        m1[f"side={s}|crossed"] = vis(lambda e, s=s: e["side"] == s, lambda f: f["label"] == "crossed")
    for rt in sorted({e["route"] for e in labels["episodes"]}):
        m1[f"route={rt}"] = vis(lambda e, rt=rt: e["route"] == rt, lambda f: True)

    train = {"episodes": [e for e in labels["episodes"] if e["route"] in PROTO["data"]["train_routes"]]}
    val = {"episodes": [e for e in labels["episodes"] if e["route"] == PROTO["data"]["validation_route"]]}

    def pred_at(t):
        return {k: ({"label": "unknown"} if v is None else {"label": "crossed" if v >= t else "not_crossed"}) for k, v in feats.items()}

    vals = [v for v in feats.values() if v is not None]
    if vals:
        grid = np.round(np.linspace(min(vals), max(vals), 600), 4)
        best = max(((v1.score(pred_at(float(t)), train)["f1"], -abs(float(t)), float(t)) for t in grid))
        t = best[2]
    else:
        t = None
    m2 = {"threshold_m_fit_on_train": t,
          "train": v1.score(pred_at(t), train) if t is not None else None,
          "validation": v1.score(pred_at(t), val) if t is not None else None}
    out = {"schema": "quan-lane6-screen-metrics-v1", "model": a.model, "raw_lanes_sha256": summ["raw_lanes_sha256"],
           "labels_sha256": PROTO["data"]["labels_sha256"], "protocol_sha256": sha(HERE / "screen_protocol_v1.json"),
           "scorer_sha256": sha(Path(__file__)), "runtime_ms": summ["runtime_ms"],
           "mean_lanes_per_frame": float(np.mean([len(r["lanes"]) for r in raw.values()])),
           "M1_visibility": m1, "M2_crossing": m2}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("metrics exist")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    v = m2["validation"] or {}
    print(a.model, "M1 all %.3f crossed %.3f" % (m1["all"]["rate"] or 0, m1["crossed"]["rate"] or 0),
          "| val cov %.3f F1 %.3f stayFP %s" % (v.get("coverage", 0), v.get("f1", 0), v.get("stay_fp_rate")), "| t", t)


def cmd_rank(a):
    ms = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.metrics]
    rule = PROTO["ranking_rule"]
    elig = [m for m in ms if PROTO["models"][m["model"]].get("fine_tunable", True)]

    def key(m):
        v = (m["M2_crossing"]["validation"] or {}).get("f1", 0.0)
        return (m["M1_visibility"]["crossed"]["rate"] or 0.0, v, m["M1_visibility"]["all"]["rate"] or 0.0, -(m["runtime_ms"]["p50"] or 1e9))

    order = sorted(elig, key=key, reverse=True)
    # tie handling per protocol: primary within 0.02 -> compare validation F1, then M1 all, then p50
    import functools

    def cmp(x, y):
        kx, ky = key(x), key(y)
        if abs(kx[0] - ky[0]) > 0.02:
            return -1 if kx[0] > ky[0] else 1
        for i in (1, 2, 3):
            if kx[i] != ky[i]:
                return -1 if kx[i] > ky[i] else 1
        return 0

    order = sorted(elig, key=functools.cmp_to_key(cmp))
    table = []
    for m in ms:
        v = m["M2_crossing"]["validation"] or {}
        table.append({"model": m["model"], "M1_crossed": m["M1_visibility"]["crossed"]["rate"], "M1_all": m["M1_visibility"]["all"]["rate"],
                      "val_coverage": v.get("coverage"), "val_f1": v.get("f1"), "val_stay_fp": v.get("stay_fp_rate"),
                      "p50_ms": m["runtime_ms"]["p50"], "fine_tunable": PROTO["models"][m["model"]].get("fine_tunable", True)})
    out = {"schema": "quan-lane6-screen-ranking-v1", "rule": rule, "order": [m["model"] for m in order],
           "top2": [m["model"] for m in order[:2]], "table": table,
           "metrics_sha256": {m["model"]: sha(p) for m, p in zip(ms, a.metrics)}, "protocol_sha256": sha(HERE / "screen_protocol_v1.json")}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("ranking exists")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["table"], indent=0)); print("order", out["order"], "top2", out["top2"])


def cmd_overlay(a):
    import cv2
    root = Path(a.raw_root)
    cap = Path(PROTO["data"]["capture_root"])
    tiles = []
    for m in PROTO["models"]:
        rp = root / m / "raw_lanes.jsonl"
        if not rp.exists():
            continue
        r = next(json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines()
                 if json.loads(l)["episode_id"] == a.episode and json.loads(l)["index"] == a.index)
        img = cv2.imread(str(cap / a.episode / "onboard" / f"{a.index:03d}.png"))
        for lane in r["lanes"]:
            pts = np.asarray(lane, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (0, 0, 255), 4)
        cv2.putText(img, f"{m}: {len(r['lanes'])} lanes", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        tiles.append(cv2.resize(img, (820, 295)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--raw", required=True); s.add_argument("--model", required=True); s.add_argument("--out", required=True)
    r = sub.add_parser("rank"); r.add_argument("--metrics", nargs="+", required=True); r.add_argument("--out", required=True)
    o = sub.add_parser("overlay"); o.add_argument("--raw-root", required=True); o.add_argument("--episode", required=True)
    o.add_argument("--index", type=int, required=True); o.add_argument("--out", required=True)
    a = ap.parse_args()
    {"score": cmd_score, "rank": cmd_rank, "overlay": cmd_overlay}[a.cmd](a)


if __name__ == "__main__":
    main()
