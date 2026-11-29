"""Round-2 arms scoring (round2_protocol_v1.json): reuse arms_score features/predict/score/select/freeze/evaluate;
fit uses the round-2 validation routes t4road46 + t10road10 (merged labels). Town03 is refused at fit time.

  merge-labels --labels L1 L2 ... --routes r1,r2 --out merged.json
  merge-raw    --raw R1.jsonl R2.jsonl --out merged.jsonl          (FT lane outputs)  [summary.json runtime of first]
  merge-v3     --preds P1.json P2.json --out merged.json
  fit / select / freeze / evaluate  -> same CLI as arms_score.py
"""
# Vendored by scripts/lane/vendor_rv2.py from cx_round2_20261002/arms_score_r2.py (sha256 73b01717a4149f5a58633e9d0e0d1d99405078dbdf75ca204ea0f93b676f270a).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("cx_round2_20261002")  # rv2 vendoring: original artifact location
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import arms_score as A  # noqa: E402

VAL_ROUTES = {"t4road46", "t10road10"}
A.PROTO = HERE / "round2_protocol_v1.json"
A.VAL_ROUTE = "t4road46+t10road10"  # recorded as fit_route by A.cmd_freeze


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_merge_labels(a):
    routes = set(a.routes.split(","))
    eps, srcs = [], []
    for p in a.labels:
        d = A.load_json(p)
        eps += [e for e in d["episodes"] if e["route"] in routes]
        srcs.append({"path": p, "sha256": sha(p)})
    Path(a.out).write_text(json.dumps({"schema": "quan-labels-merged-v1", "sources": srcs, "routes": sorted(routes), "episodes": eps}) + "\n", encoding="utf-8")
    print(len(eps), "episodes")


def cmd_merge_raw(a):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for p in a.raw:
            fh.write(Path(p).read_text(encoding="utf-8"))
    summ = A.load_json(Path(a.raw[0]).parent / "summary.json")
    summ["merged_from"] = [{"path": p, "sha256": sha(p)} for p in a.raw]
    (out.parent / "summary.json").write_text(json.dumps(summ, indent=1) + "\n", encoding="utf-8")


def cmd_merge_v3(a):
    ds = [A.load_json(p) for p in a.preds]
    Path(a.out).write_text(json.dumps({"schema": "quan-predictor-v3-preds-merged-v1", "runtime_ms": ds[0]["runtime_ms"],
                                       "sources": [{"path": p, "sha256": sha(p)} for p in a.preds],
                                       "frames": [f for d in ds for f in d["frames"]]}) + "\n", encoding="utf-8")


def cmd_fit(a):
    labels = A.load_json(a.labels)
    if any("t3road" in e["route"] or e["episode_id"].startswith("test__") for e in labels["episodes"]):
        raise SystemExit("Town03/test episodes are never used for fit")
    val = A.subset(labels, lambda e: e["route"] in VAL_ROUTES)
    best = None
    for variant in (["per_frame", "temporal_causal"] if a.arm.startswith("V3") else ["tracked_lane"]):
        feats = A.features(a.arm.replace("r2", ""), a.input, val, variant)
        vals = [v for v in feats.values() if v is not None]
        for t in np.round(np.linspace(min(vals), max(vals), 800), 4):
            s = A.sc.v1.score(A.predict(feats, float(t)), val)
            cand = (s["f1"], -abs(float(t)), variant, float(t), s)
            if best is None or cand[:2] > best[:2]:
                best = cand
    _, _, variant, t, s = best
    per_route = {r: A.sc.v1.score(A.predict(A.features(a.arm.replace("r2", ""), a.input, A.subset(val, lambda e, r=r: e["route"] == r), variant), t),
                                  A.subset(val, lambda e, r=r: e["route"] == r)) for r in sorted(VAL_ROUTES)}
    out = {"schema": "quan-arm-candidate-r2-v1", "arm": a.arm, "variant": variant, "threshold_m": t, "t4road46": s,
           "note": "key 't4road46' kept for arms_score compatibility; it holds the MERGED round-2 validation (t4road46 + t10road10)",
           "per_route": per_route, "input": str(a.input), "input_sha256": sha(a.input), "labels_sha256": sha(a.labels),
           "protocol_sha256": sha(A.PROTO), "scorer_sha256": sha(Path(__file__)), "runtime_ms": A.a_runtime(a)}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(a.arm, variant, "t", t, {k: round(s[k], 4) if isinstance(s[k], float) else s[k] for k in ("coverage", "f1", "precision", "recall", "stay_fp_rate")},
          {r: round(v["f1"], 3) for r, v in per_route.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge-labels"); m.add_argument("--labels", nargs="+", required=True); m.add_argument("--routes", required=True); m.add_argument("--out", required=True)
    r = sub.add_parser("merge-raw"); r.add_argument("--raw", nargs="+", required=True); r.add_argument("--out", required=True)
    v = sub.add_parser("merge-v3"); v.add_argument("--preds", nargs="+", required=True); v.add_argument("--out", required=True)
    f = sub.add_parser("fit"); f.add_argument("--arm", required=True, choices=["FT1r2", "FT2r2", "V3r2"])
    f.add_argument("--input", required=True); f.add_argument("--labels", required=True); f.add_argument("--out", required=True)
    s = sub.add_parser("select"); s.add_argument("--cands", nargs="+", required=True); s.add_argument("--out", required=True)
    z = sub.add_parser("freeze"); z.add_argument("--cand", required=True); z.add_argument("--model-artifact"); z.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--profile", required=True); e.add_argument("--input", required=True)
    e.add_argument("--labels", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"merge-labels": cmd_merge_labels, "merge-raw": cmd_merge_raw, "merge-v3": cmd_merge_v3, "fit": cmd_fit,
     "select": A.cmd_select, "freeze": A.cmd_freeze, "evaluate": A.cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
