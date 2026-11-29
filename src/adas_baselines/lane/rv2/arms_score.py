"""Arms scoring per arms_protocol_v1.json (+ amend1). Windows python (repo src on path via predictor_ch).

  fit      --arm FT1|FT2|V3 --input RAW_LANES.jsonl|V3_PREDS.json --labels L --out cand_ARM.json
           (threshold [+ V3 variant] = argmax crossing F1 on Town04 validation route t4road46; tie -> smaller |t|)
  select   --cands c1 c2 c3 --out selection.json        (arm rule of the protocol)
  freeze   --cand cand_X.json --out profile.json         (immutable profile; refuses to overwrite)
  evaluate --profile P --input RAW|PREDS --labels TOWN05_LABELS --out metrics.json   (one-shot)
"""
# Vendored by scripts/lane/vendor_rv2.py from cs_finetune_arms_20261002/arms_score.py (sha256 c797b17385c86ba7a7279a187c7f707af8bc4df154276ae9536b9cb67e1f9b14).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("cs_finetune_arms_20261002")  # rv2 vendoring: original artifact location
SCREEN = HERE.parent / "cq_lane6_screen_20261002"
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import screen_score_v1 as sc  # noqa: E402  (lane_wheel_y, Tracker, feature_of, v1.score)

PROTO = HERE / "arms_protocol_v1.json"
VAL_ROUTE = "t4road46"
TEMPORAL_N, TEMPORAL_MAX_AGE_NS = 3, 500_000_000


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def features(arm: str, inp: str, labels: dict, variant: str | None = None) -> dict:
    """(episode_id, index) -> signed contact-beyond-boundary value or None. Causal per episode."""
    out = {}
    if arm.startswith("FT"):
        raw = {}
        for line in Path(inp).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            raw[(r["episode_id"], r["index"])] = r
        for e in labels["episodes"]:
            tr = sc.Tracker(e["side"])
            for f in e["frames"]:
                r = raw.get((e["episode_id"], f["index"]))
                if r is None:
                    continue
                ys = [y for y in (sc.lane_wheel_y(l) for l in r["lanes"]) if y is not None]
                y = tr.update(ys, f["timestamp_ns"])
                out[(e["episode_id"], f["index"])] = None if y is None else sc.feature_of(y, e["side"])
    else:
        pr = {(r["episode_id"], r["index"]): r for r in load_json(inp)["frames"]}
        for e in labels["episodes"]:
            hist: deque = deque()
            for f in e["frames"]:
                r = pr.get((e["episode_id"], f["index"]))
                if r is None:
                    continue
                v, ts = r["margin_pred_m"], r["timestamp_ns"]
                if variant == "temporal_causal":
                    hist.append((ts, v))
                    while hist and ts - hist[0][0] > TEMPORAL_MAX_AGE_NS:
                        hist.popleft()
                    v = float(np.median([x for _, x in list(hist)[-TEMPORAL_N:]]))
                out[(e["episode_id"], f["index"])] = v
    return out


def predict(feats: dict, t: float) -> dict:
    return {k: ({"label": "unknown"} if v is None else {"label": "crossed" if v >= t else "not_crossed"}) for k, v in feats.items()}


def subset(labels, fn):
    return {"episodes": [e for e in labels["episodes"] if fn(e)]}


def strata(pred, labels):
    res = {"all": sc.v1.score(pred, labels)}
    for key in ("side", "route", "maneuver"):
        for val in sorted({e[key] for e in labels["episodes"]}):
            res[f"{key}={val}"] = sc.v1.score(pred, subset(labels, lambda e, k=key, v=val: e[k] == v))
    return res


def cmd_fit(a):
    labels = load_json(a.labels)
    if any("Town05" in str(e.get("episode_id", "")) or e["episode_id"].startswith("test__") for e in labels["episodes"]):
        raise SystemExit("fit is Town04-only")
    val = subset(labels, lambda e: e["route"] == VAL_ROUTE)
    best = None
    for variant in (["per_frame", "temporal_causal"] if a.arm == "V3" else ["tracked_lane"]):
        feats = features(a.arm, a.input, val, variant)
        vals = [v for v in feats.values() if v is not None]
        for t in np.round(np.linspace(min(vals), max(vals), 800), 4):
            s = sc.v1.score(predict(feats, float(t)), val)
            cand = (s["f1"], -abs(float(t)), variant, float(t), s)
            if best is None or cand[:2] > best[:2]:
                best = cand
    f1, _, variant, t, s = best
    out = {"schema": "quan-arm-candidate-v1", "arm": a.arm, "variant": variant, "threshold_m": t, "t4road46": s,
           "input": str(a.input), "input_sha256": sha(a.input), "labels_sha256": sha(a.labels),
           "protocol_sha256": sha(PROTO), "scorer_sha256": sha(Path(__file__)), "runtime_ms": a_runtime(a)}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(a.arm, variant, "t", t, {k: round(s[k], 4) if isinstance(s[k], float) else s[k] for k in ("coverage", "f1", "precision", "recall", "stay_fp_rate")})


def a_runtime(a):
    p = Path(a.input)
    if p.suffix == ".jsonl":
        return load_json(p.parent / "summary.json")["runtime_ms"]
    return load_json(p).get("runtime_ms")


def cmd_select(a):
    cands = [load_json(c) for c in a.cands]

    def key(c):
        s = c["t4road46"]
        return (s["coverage"] >= 0.90, s["f1"])

    ok = [c for c in cands if c["t4road46"]["coverage"] >= 0.90]
    pool = ok or cands
    top = max(c["t4road46"]["f1"] for c in pool)
    tied = [c for c in pool if top - c["t4road46"]["f1"] <= 0.01]
    tied.sort(key=lambda c: ((c["t4road46"]["stay_fp_rate"] or 0.0), (c["runtime_ms"] or {}).get("p50") or 1e9))
    win = tied[0]
    out = {"schema": "quan-arm-selection-v1", "selected_arm": win["arm"], "coverage_gate_met_on_val": bool(ok),
           "table": [{"arm": c["arm"], "variant": c["variant"], "threshold_m": c["threshold_m"],
                      **{k: c["t4road46"][k] for k in ("coverage", "f1", "precision", "recall", "stay_fp_rate")},
                      "p50_ms": (c["runtime_ms"] or {}).get("p50")} for c in cands],
           "cands_sha256": {c["arm"]: sha(p) for c, p in zip(cands, a.cands)}, "protocol_sha256": sha(PROTO),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["table"], indent=0)); print("selected", win["arm"])


def cmd_freeze(a):
    c = load_json(a.cand)
    o = Path(a.out)
    if o.exists():
        raise SystemExit("frozen profile exists; immutable")
    prof = {"schema": "quan-onboard-crossing-profile-v3", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "arm": c["arm"], "variant": c["variant"], "threshold_m": c["threshold_m"], "fit_route": VAL_ROUTE,
            "fit_metrics_t4road46": c["t4road46"], "candidate_sha256": sha(a.cand), "model_artifact": a.model_artifact,
            "model_artifact_sha256": sha(a.model_artifact) if a.model_artifact else None,
            "camera": sc.v1.CAMERA.to_dict(), "mount": sc.v1.OC, "vehicle": sc.v1.VEHICLE.to_dict(),
            "feature": "FT: lanes->ground y(1.25 m)->generic tracker->signed contact-beyond-boundary; V3: regressed margin_m",
            "unknown_rule": "FT: tracker has no candidate in gate (or never initialised) -> unknown; V3: none (always predicts)",
            "inference_inputs": "onboard RGB + timestamp + query side + own causal state only",
            "town05_used_before_freeze": False, "protocol_sha256": sha(PROTO), "scorer_sha256": sha(Path(__file__))}
    o.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print("profile_sha256", sha(o))


def cmd_evaluate(a):
    prof = load_json(a.profile)
    if prof.get("status") != "frozen":
        raise SystemExit("profile not frozen")
    labels = load_json(a.labels)
    feats = features(prof["arm"], a.input, labels, prof["variant"])
    pred = predict(feats, prof["threshold_m"])
    res = strata(pred, labels)
    delays = []
    for e in labels["episodes"]:
        if e.get("first_hit_frame") is None:
            continue
        ph = next((f["index"] for f in e["frames"] if pred.get((e["episode_id"], f["index"]), {}).get("label") == "crossed"), None)
        delays.append({"episode": e["episode_id"], "label_first_hit": e["first_hit_frame"], "pred_first_hit": ph,
                       "delay_frames": None if ph is None else ph - e["first_hit_frame"]})
    o = Path(a.out)
    if o.exists():
        raise SystemExit("metrics exist")
    o.write_text(json.dumps({"schema": "quan-arm-eval-metrics-v1", "profile_sha256": sha(a.profile), "labels_sha256": sha(a.labels),
                             "input_sha256": sha(a.input), "strata": res, "first_hit_delay": delays,
                             "predictions": {f"{k[0]}#{k[1]}": {**v, "value": feats[k]} for k, v in pred.items()}}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in s.items() if m in ("coverage", "f1", "stay_fp_rate")} for k, s in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--arm", required=True, choices=["FT1", "FT2", "V3"])
    f.add_argument("--input", required=True); f.add_argument("--labels", required=True); f.add_argument("--out", required=True)
    s = sub.add_parser("select"); s.add_argument("--cands", nargs="+", required=True); s.add_argument("--out", required=True)
    z = sub.add_parser("freeze"); z.add_argument("--cand", required=True); z.add_argument("--model-artifact"); z.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--profile", required=True); e.add_argument("--input", required=True)
    e.add_argument("--labels", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fit": cmd_fit, "select": cmd_select, "freeze": cmd_freeze, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
