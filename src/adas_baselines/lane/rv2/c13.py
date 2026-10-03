"""C13 (marking_v6_protocol_v1_amend6.json): C12 recipe + extra Town12 development routes (train only).
  python c13.py train --seed S
  python c13.py select --out marking_v6_selection_v6.json"""
# Vendored by scripts/lane/vendor_rv2.py from do_marking_v6_20261003/c13.py (sha256 a67b2ee01e3b7db0bd15b43ce5082221b5fd2b5c2f776fd2e0f64b75665046b6).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import json
from datetime import datetime, timezone

from . import c12
from .c10 import V, HERE, sha

S12B = HERE.parent / "dr_town12dev_20261003"
EXTRA = [f"town12b_{w}={S12B}/s5_town12b_{w}.npz={S12B}/s6_town12b_{w}.npz={S12B}/gt5_town12b_{w}.json" for w in ("ClearNoon", "WetCloudySunset")]
PAIRS = c12.PAIRS + EXTRA
VAL, CALIB = c12.VAL, c12.CALIB


def cmd_train(a):
    c12.PAIRS = PAIRS
    c12.OUT = HERE / "c13_run1"
    c12.cmd_train(a)


def cmd_select(a):
    o = HERE / a.out
    if o.exists():
        raise SystemExit("exists")
    data, gt, meta = V.load_pairs(PAIRS)
    eps = gt["episodes"]
    tr = [e for e in eps if e["route"] not in VAL and e["route"] not in CALIB]
    cal = [e for e in eps if e["route"] in CALIB]
    va = [e for e in eps if e["route"] in VAL]
    sc = lambda p, ee: V.M4.score(p, {"episodes": ee})
    eng = c12.EnsEngine(data)
    fits = [json.loads((HERE / "c13_run1" / f"seed{s}" / "fit.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]
    c4 = json.loads((c12.c10.M / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    models = [{"model": f["model"], "model_sha256": f["model_sha256"]} for f in fits]
    taus = []
    for tau in c12.C.TAUS:
        p, _ = eng.run({"models": models, "tau": tau, "c4": c4, "f_min": 0.0}, veto=False)
        taus.append((tau, sc(p, cal)))
    okt = [t for t in taus if t[1]["coverage"] >= 0.90]
    tau = max(okt or taus, key=lambda t: (t[1]["macro_recall_type"] if okt else t[1]["coverage"], t[1]["coverage"]))[0]
    print("ensemble calib", [(t, round(m["coverage"], 3), round(m["macro_recall_type"], 3)) for t, m in taus], "-> tau", tau, flush=True)
    vf = []
    for fm in (0.2, 0.3, 0.4):
        prm = {"models": models, "tau": tau, "c4": c4, "f_min": fm}
        p, n = eng.run(prm, True)
        vf.append({"params": prm, "train": sc(p, tr), "val": sc(p, va), "vetoed": n, "_pred": p})
        print("C13 f_min", fm, "TRAIN", {k: round(x, 3) for k, x in vf[-1]["train"].items() if isinstance(x, float)},
              "VAL", {k: round(x, 3) for k, x in vf[-1]["val"].items() if isinstance(x, float)}, flush=True)
    ok = [f for f in vf if f["train"]["coverage"] >= 0.90]
    c13 = max(ok or vf, key=lambda f: (f["train"]["macro_recall_type"] if ok else f["train"]["coverage"], f["train"]["coverage"]))
    s5 = json.loads((HERE / "marking_v6_selection_v5.json").read_text(encoding="utf-8"))
    p12, n12 = eng.run(s5["params"], True)
    per = {"C12": {"params": s5["params"], "train": sc(p12, tr), "val": sc(p12, va), "vetoed": n12, "_pred": p12}, "C13": c13}
    for c, v in per.items():
        print(c, "VAL", {k: round(x, 3) for k, x in v["val"].items() if isinstance(x, float)})
        v["val_per_route"] = {}
        for r in sorted(VAL):
            for s in ("left", "right"):
                sub = [e for e in va if e["route"] == r and e["side"] == s]
                if sub:
                    m = sc(v["_pred"], sub)
                    v["val_per_route"][f"{r}/{s}"] = m
                    print("   ", r, s, m["frames_gt"], round(m["coverage"], 3), round(m["type_accuracy"], 3))
    for v in per.values():
        v.pop("_pred")
    elig = [c for c in per if per[c]["val"]["coverage"] >= 0.90]
    pool = elig or list(per)
    top = max(per[c]["val"]["macro_recall_type"] for c in pool)
    tied = sorted([c for c in pool if top - per[c]["val"]["macro_recall_type"] <= 0.01],
                  key=lambda c: (-(per[c]["val"]["multiplicity_accuracy"] or 0), -per[c]["val"]["coverage"]))
    s = per[tied[0]]
    sel = {"schema": "quan-marking-v6-selection-v6", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "params": s["params"], "per_candidate": per, "ensemble_tau_calibration": taus, "inputs": meta,
           "town13_allowed": bool(s["val"]["type_accuracy"] >= 0.95 and s["val"]["coverage"] >= 0.90),
           "file_sha256": {p: sha(HERE / p) for p in ("marking_v6_protocol_v1_amend6.json", "c12.py", "c13.py")}, "town13_frames_rendered_before": 0}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("SELECTED", tied[0], "town13_allowed", sel["town13_allowed"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"train": cmd_train, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
