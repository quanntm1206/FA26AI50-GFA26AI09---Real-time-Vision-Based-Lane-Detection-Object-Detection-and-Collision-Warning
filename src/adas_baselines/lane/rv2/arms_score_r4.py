"""Round-4 crossing scoring (round4_protocol_v1.json): FT lanes -> ground -> geometry mode (frozen G2) -> generic tracker
-> signed contact-beyond-boundary feature, optional causal hold. Threshold fit on round-3 validation routes only.

  merge-labels --labels L1 L2 ... --routes r1,r2 --out merged.json
  merge-raw    --raw R1.jsonl R2.jsonl ... --out DIR/raw_lanes.jsonl
  fit      --arm NAME --input RAW --labels MERGED --hold on|off --out cand.json
  freeze   --cand cand.json --model-artifact CKPT --out profile.json
  evaluate --profile P --input RAW --labels L --out metrics.json [--per-episode]
"""
# Vendored by scripts/lane/vendor_rv2.py from di_round4_20261002/arms_score_r4.py (sha256 5564233c92c260b05b91d7fcc60b5b2851bd136523e0ff1cbfe3eb36f538d340).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("di_round4_20261002")  # rv2 vendoring: original artifact location
INX = HERE.parent
# rv2 vendoring: sys.path hack removed (package-relative imports)
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import screen_score_v1 as S  # noqa: E402
from . import arms_score_r2 as R2  # noqa: E402  (merge helpers)
from adas_baselines.lane.intrusion import project_image_points_to_ground  # noqa: E402
from . import boundary_geometry_v2 as G  # noqa: E402

PROTO = HERE / "round4_protocol_v1.json"
VAL_ROUTES = {"t4road46", "t10road10", "t3road20", "t7road20"}  # round 4
GEOMETRY_MODE = json.loads((HERE / "geometry_selection_v1.json").read_text(encoding="utf-8"))["selected"]
HOLD_MIN, HOLD_NS = 0.30, 500_000_000


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ground(pts):
    g = []
    for p in pts:
        try:
            g.extend(project_image_points_to_ground([tuple(p)], S.v1.CAMERA))
        except Exception:
            pass
    return [(x, -y) for x, y, _ in g]


class CrossingHold:
    """Causal: keep 'crossed' for <= HOLD_NS after a confident crossed frame when the boundary is lost."""

    def __init__(self, min_margin=HOLD_MIN, max_ns=HOLD_NS):
        self.min_margin, self.max_ns, self.t_conf = min_margin, max_ns, None

    def step(self, value, ts, t):
        if value is not None:
            if value >= max(t, self.min_margin):
                self.t_conf = ts
            return {"label": "crossed" if value >= t else "not_crossed", "value": value, "reason_codes": []}
        if self.t_conf is not None and ts - self.t_conf <= self.max_ns:
            return {"label": "crossed", "value": None, "reason_codes": ["HOLD_FROM_CONFIDENT_CROSSED"]}
        return {"label": "unknown", "value": None, "reason_codes": ["BOUNDARY_LOST"]}


def features(raw_path, labels):
    raw = {}
    for line in Path(raw_path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r["lanes"]
    out = {}
    for e in labels["episodes"]:
        tr = S.Tracker(e["side"])
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            if k not in raw:
                continue
            ys = G.candidates([ground(l) for l in raw[k]], GEOMETRY_MODE)
            y = tr.update(ys, f["timestamp_ns"])
            out[k] = (None if y is None else S.feature_of(y, e["side"]), f["timestamp_ns"])
    return out


def predict(feats, labels, t, hold: bool):
    pred = {}
    for e in labels["episodes"]:
        h = CrossingHold()
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            if k not in feats:
                continue
            v, ts = feats[k]
            if hold:
                pred[k] = h.step(v, ts, t)
            else:
                pred[k] = {"label": "unknown", "value": None} if v is None else {"label": "crossed" if v >= t else "not_crossed", "value": v}
    return pred


def cmd_fit(a):
    labels = load(a.labels)
    if any(e["route"].startswith(("t6road", "t11road", "t12road", "t13road", "t15road")) for e in labels["episodes"]):
        raise SystemExit("unseen candidate maps are never used for fit")
    val = {"episodes": [e for e in labels["episodes"] if e["route"] in VAL_ROUTES]}
    feats = features(a.input, val)
    vals = [v for v, _ in feats.values() if v is not None]
    best = None
    for t in np.round(np.linspace(min(vals), max(vals), 800), 4):
        s = S.v1.score(predict(feats, val, float(t), a.hold == "on"), val)
        if best is None or (s["f1"], -abs(float(t))) > (best[1]["f1"], -abs(best[0])):
            best = (float(t), s)
    t, s = best
    per_route = {r: S.v1.score(predict(feats, val, t, a.hold == "on"), {"episodes": [e for e in val["episodes"] if e["route"] == r]})
                 for r in sorted(VAL_ROUTES)}
    summ = load(Path(a.input).parent / "summary.json")
    out = {"schema": "quan-arm-candidate-r4-v1", "arm": a.arm, "geometry": GEOMETRY_MODE, "hold": a.hold, "threshold_m": t,
           "val": s, "per_route": per_route, "input": str(a.input), "input_sha256": sha(a.input), "labels_sha256": sha(a.labels),
           "protocol_sha256": sha(PROTO), "scorer_sha256": sha(Path(__file__)), "runtime_ms": summ.get("runtime_ms")}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(a.arm, "hold", a.hold, "t", t, {k: round(s[k], 4) if isinstance(s[k], float) else s[k] for k in ("coverage", "f1", "precision", "recall", "stay_fp_rate")},
          {r: (round(v["coverage"], 3), round(v["f1"], 3), v["stay_fp_rate"]) for r, v in per_route.items()})


def cmd_freeze(a):
    c = load(a.cand)
    o = Path(a.out)
    if o.exists():
        raise SystemExit("frozen profile exists; immutable")
    prof = {"schema": "quan-onboard-crossing-profile-r4", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "arm": c["arm"], "geometry": c["geometry"], "hold": c["hold"], "threshold_m": c["threshold_m"], "fit_routes": sorted(VAL_ROUTES),
            "fit_metrics": c["val"], "candidate_sha256": sha(a.cand), "model_artifact": a.model_artifact, "model_artifact_sha256": sha(a.model_artifact),
            "camera": S.v1.CAMERA.to_dict(), "mount": S.v1.OC, "vehicle": S.v1.VEHICLE.to_dict(),
            "inference_inputs": "onboard RGB + timestamp + query side + own causal state only", "unseen_used_before_freeze": False,
            "protocol_sha256": sha(PROTO), "scorer_sha256": sha(Path(__file__)), "geometry_module_sha256": sha(HERE / "boundary_geometry_v2.py")}
    o.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print("profile_sha256", sha(o))


def cmd_evaluate(a):
    prof = load(a.profile)
    if prof.get("status") != "frozen" or prof["geometry"] != GEOMETRY_MODE:
        raise SystemExit("profile not frozen or geometry mismatch")
    labels = load(a.labels)
    feats = features(a.input, labels)
    pred = predict(feats, labels, prof["threshold_m"], prof["hold"] == "on")
    res = {"all": S.v1.score(pred, labels)}
    for key in ("side", "route", "maneuver"):
        for val in sorted({e[key] for e in labels["episodes"]}):
            res[f"{key}={val}"] = S.v1.score(pred, {"episodes": [e for e in labels["episodes"] if e[key] == val]})
    per_ep = []
    for e in labels["episodes"]:
        s = S.v1.score(pred, {"episodes": [e]})
        per_ep.append({"episode": e["episode_id"], "route": e["route"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
                       "stay_n": s["tn"] + s["fp"] if e["maneuver"] == "stay" else 0, "stay_fp": s["fp"] if e["maneuver"] == "stay" else 0,
                       "covered": s["covered_frames"], "labeled": s["labeled_frames"]})
    o = Path(a.out)
    if o.exists():
        raise SystemExit("metrics exist")
    o.write_text(json.dumps({"schema": "quan-arm-eval-metrics-r3", "profile_sha256": sha(a.profile), "labels_sha256": sha(a.labels),
                             "input_sha256": sha(a.input), "strata": res, "per_episode": per_ep,
                             "predictions": {f"{k[0]}#{k[1]}": v for k, v in pred.items()}}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in s.items() if m in ("coverage", "f1", "precision", "recall", "stay_fp_rate")}
                      for k, s in res.items() if k == "all" or k.startswith("route") or k.startswith("side")}, indent=1))


def bootstrap_ci(per_episode, metric, n=2000, seed=17):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = [per_episode[i] for i in rng.integers(0, len(per_episode), len(per_episode))]
        tp, fp, fn = (sum(e[k] for e in s) for k in ("tp", "fp", "fn"))
        if metric == "f1":
            vals.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        elif metric == "coverage":
            lab = sum(e["labeled"] for e in s); vals.append(sum(e["covered"] for e in s) / lab if lab else 0.0)
        else:
            n_stay = sum(e["stay_n"] for e in s); vals.append(sum(e["stay_fp"] for e in s) / n_stay if n_stay else 0.0)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cmd_ci(a):
    m = load(a.metrics)
    out = {k: bootstrap_ci(m["per_episode"], k) for k in ("f1", "coverage", "stay_fp")}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-bootstrap-ci-v1", "metrics_sha256": sha(a.metrics), "n_boot": 2000, "seed": 17,
                             "unit": "episode", "ci95": out}, indent=1) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge-labels"); m.add_argument("--labels", nargs="+", required=True); m.add_argument("--routes", required=True); m.add_argument("--out", required=True)
    r = sub.add_parser("merge-raw"); r.add_argument("--raw", nargs="+", required=True); r.add_argument("--out", required=True)
    f = sub.add_parser("fit"); f.add_argument("--arm", required=True); f.add_argument("--input", required=True)
    f.add_argument("--labels", required=True); f.add_argument("--hold", choices=["on", "off"], required=True); f.add_argument("--out", required=True)
    z = sub.add_parser("freeze"); z.add_argument("--cand", required=True); z.add_argument("--model-artifact", required=True); z.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--profile", required=True); e.add_argument("--input", required=True)
    e.add_argument("--labels", required=True); e.add_argument("--out", required=True)
    c = sub.add_parser("ci"); c.add_argument("--metrics", required=True); c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"merge-labels": R2.cmd_merge_labels, "merge-raw": R2.cmd_merge_raw, "fit": cmd_fit, "freeze": cmd_freeze,
     "evaluate": cmd_evaluate, "ci": cmd_ci}[a.cmd](a)


if __name__ == "__main__":
    main()
