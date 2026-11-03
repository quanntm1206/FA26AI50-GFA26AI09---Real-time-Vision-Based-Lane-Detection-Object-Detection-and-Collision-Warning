"""C10 (marking_v6_protocol_v1_amend3.json): C7 + paint-fraction veto on CNN 'solid'.
  python c10.py select --out marking_v6_selection_v3.json
  python c10.py evaluate --selection SEL --pairs TAG=S0=S1=GT ... --out OUT.json"""
# Vendored by scripts/lane/vendor_rv2.py from do_marking_v6_20261003/c10.py (sha256 77aab5ddfe1f092a8753f8e678f5d64313694addfff517f6f3725789afdc9db4).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("do_marking_v6_20261003")  # rv2 vendoring: original artifact location
M = HERE.parent / "dl_marking_v5_20261003"
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import marking_v5 as V  # noqa: E402
from . import marking_cnn_v5 as C  # noqa: E402

AM = json.loads((HERE / "marking_v6_protocol_v1_amend3.json").read_text(encoding="utf-8"))
VAL = set(AM["split"]["validation_routes"])
S12, S11 = HERE.parent / "dm_town12_oneshot_20261003", HERE.parent / "dp_town11_oneshot_20261003"
R3, R4 = M.parent / "dc_round3_20261002", M.parent / "di_round4_20261002"
TAGS = ["town04_extra", "dev_town04_v4", "r2_town05", "r2_town10hd", "town03_eval", "town07_ClearNoon", "town07_WetCloudySunset",
        "r3_t03_ClearNoon", "r3_t03_WetCloudySunset", "r3_t03_ClearSunset", "r3_t05_ClearNoon", "r3_t05_WetCloudySunset", "r3_t05_ClearSunset"]
W2 = ("ClearNoon", "WetCloudySunset")
PAIRS = [f"{t}={M}/s5_{t}.npz={M}/s6_{t}.npz={R3}/gt3_{t}.json" for t in TAGS] + \
        [f"town15_{w}={M}/s5_town15_{w}.npz={M}/s6_town15_{w}.npz={R4}/gt4_town15_{w}.json" for w in W2] + \
        [f"town12_{w}={S12}/s5_town12_{w}.npz={S12}/s6_town12_{w}.npz={M}/gt5_town12_{w}.json" for w in W2] + \
        [f"town11_{w}={S11}/s5_town11_{w}.npz={S11}/s6_town11_{w}.npz={S11}/gt5_town11_{w}.json" for w in W2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paint_fraction(g, x_max, prm):
    """Fraction of C4-tracked evidence rows (x <= x_max) with a detected stripe (same tracking as frame_decision_c2(track=True))."""
    if not np.isfinite(x_max):
        return None
    mid = g.shape[1] // 2
    c, half = mid, V.HALF
    lo, hi = max(half, mid - 10), min(g.shape[1] - 1 - half, mid + 10)
    ev = pt = 0
    for i, x in enumerate(V.XS):
        if x > x_max:
            continue
        st = V.detect_row(g[i, c - half:c + half + 1], prm)
        if st is None:
            continue
        ev += 1
        if not st:
            continue
        pt += 1
        main = max(st, key=lambda s: s[0])
        second = [s for s in st if s is not main and s[0] >= prm["rho"] * main[0] and 0.10 <= abs(s[1] - main[1]) <= 0.45]
        target = 0.5 * (main[1] + max(second, key=lambda s: s[0])[1]) if second else main[1]
        c = int(np.clip(c + np.clip(round(target / 0.03), -1, 1), lo, hi))
    return pt / ev if ev else None


def run_c10(data, prm):
    if sha(prm["model"]) != prm["model_sha256"]:
        raise ValueError("model hash mismatch")
    frames = C.frames_of(data, {"episodes": []})
    model = C.load_model(prm["model"])
    idx = [i for i, f in enumerate(frames) if f[2] is not None]
    probs = C.predict_probs(model, [frames[i][2] for i in idx])
    pk = {f"{frames[i][0]}::{frames[i][1]}": probs[n] for n, i in enumerate(idx)}
    col, mult = C.c4_frames(data, prm["c4"])
    fd = C.frame_decisions(frames, pk, prm["tau"], col, mult)
    rule, frac = {}, {}
    for tag, d in data:
        for key, g, yl, st, xo in zip(d["keys1"], d["gray1"], d["yellow1"], d["status1"], d["xobs1"]):
            k = f"{tag}::{key}"
            if fd.get(k, {}).get("type") == "solid":
                frac[k] = paint_fraction(g, float(xo[1]), prm["c4"])
                rule[k] = V.frame_decision_c2(g, yl, str(st), float(xo[1]), prm["c4"], track=True)
    vetoed = 0
    for k, f in frac.items():
        if f is not None and f < prm["f_min"]:
            vetoed += 1
            r = rule[k]
            fd[k] = ({"type": r["type"], "multiplicity": r["multiplicity"], "color": r["color"], "reason": None} if r.get("type")
                     else {"type": None, "reason": "SOLID_VETO_LOW_PAINT"})
    out = C.vote(frames, fd)
    out["__vetoed__"] = vetoed
    return out


def scores(pred, eps):
    return V.M4.score({k: v for k, v in pred.items() if k != "__vetoed__"}, {"episodes": eps})


def cmd_select(a):
    o = HERE / a.out
    if o.exists():
        raise SystemExit("exists")
    data, gt, meta = V.load_pairs(PAIRS)
    eps = gt["episodes"]
    tr = [e for e in eps if e["route"] not in VAL]
    va = [e for e in eps if e["route"] in VAL]
    v3 = json.loads((M / "marking_v5_selection_v3.json").read_text(encoding="utf-8"))
    base = v3["params"]
    per = {}
    pred7 = V.run_all(data, "C7", base)
    per["C7"] = {"params": base, "train": scores(pred7, tr), "val": scores(pred7, va)}
    fits = []
    for fm in AM["candidate"]["grid"]["f_min"]:
        prm = dict(base, f_min=fm)
        p = run_c10(data, prm)
        fits.append((prm, scores(p, tr), scores(p, va), p["__vetoed__"]))
        print("C10 f_min", fm, "vetoed", p["__vetoed__"], "TRAIN", {k: round(x, 3) for k, x in fits[-1][1].items() if isinstance(x, float)},
              "VAL", {k: round(x, 3) for k, x in fits[-1][2].items() if isinstance(x, float)}, flush=True)
    ok = [f for f in fits if f[1]["coverage"] >= 0.90]
    best = max(ok or fits, key=lambda f: (f[1]["macro_recall_type"] if ok else f[1]["coverage"], f[1]["coverage"]))
    per["C10"] = {"params": best[0], "train": best[1], "val": best[2], "vetoed_frames": best[3]}
    for c in per:
        print(c, "VAL", {k: round(x, 3) for k, x in per[c]["val"].items() if isinstance(x, float)})
        for r in sorted(VAL):
            for s in ("left", "right"):
                sub = [e for e in va if e["route"] == r and e["side"] == s]
                if sub:
                    m = scores(pred7 if c == "C7" else run_cache(data, per[c]["params"]), sub)
                    print("   ", r, s, m["frames_gt"], round(m["coverage"], 3), round(m["type_accuracy"], 3))
    elig = [c for c in per if per[c]["val"]["coverage"] >= 0.90]
    pool = elig or list(per)
    top = max(per[c]["val"]["macro_recall_type"] for c in pool)
    tied = sorted([c for c in pool if top - per[c]["val"]["macro_recall_type"] <= 0.01],
                  key=lambda c: (-(per[c]["val"]["multiplicity_accuracy"] or 0), -per[c]["val"]["coverage"]))
    sel = {"schema": "quan-marking-v6-selection-v3", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "params": per[tied[0]]["params"], "per_candidate": per, "inputs": meta,
           "town13_allowed": bool(per[tied[0]]["val"]["type_accuracy"] >= 0.95 and per[tied[0]]["val"]["coverage"] >= 0.90),
           "file_sha256": {p: sha(HERE / p) for p in ("marking_v6_protocol_v1_amend3.json", "c10.py")}, "town13_frames_rendered_before": 0}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("SELECTED", tied[0], "town13_allowed", sel["town13_allowed"])


_CACHE = {}


def run_cache(data, prm):
    k = json.dumps(prm, sort_keys=True)
    if k not in _CACHE:
        _CACHE[k] = run_c10(data, prm)
    return _CACHE[k]


def cmd_evaluate(a):
    sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    if sel.get("status") != "frozen":
        raise SystemExit("not frozen")
    data, gt, meta = V.load_pairs(a.pairs)
    pred = V.run_all(data, "C7", sel["params"]) if sel["selected"] == "C7" else run_c10(data, sel["params"])
    vet = pred.pop("__vetoed__", None)
    res = {"all": V.M4.score(pred, gt)}
    for key in ("route", "side"):
        for v in sorted({e[key] for e in gt["episodes"]}):
            res[f"{key}={v}"] = V.M4.score(pred, {"episodes": [e for e in gt["episodes"] if e[key] == v]})
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-marking-v6-metrics-v1", "selection_sha256": sha(a.selection), "inputs": meta, "vetoed": vet,
                             "strata": res, "unknown_reasons": Counter(p["reason"] for p in pred.values() if p["type"] is None), "predictions": pred}) + "\n",
                 encoding="utf-8")
    for k, v in res.items():
        print(f"{k:18s} n={v['frames_gt']:5d} cov={v['coverage']:.3f} acc={v['type_accuracy']:.3f} rec={v['recall']} mult={v['multiplicity_accuracy']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--selection", required=True); e.add_argument("--pairs", nargs="+", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"select": cmd_select, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
