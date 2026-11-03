"""C12 (marking_v6_protocol_v1_amend5.json): 3-seed CNN ensemble + C4 multiplicity gate + paint-fraction veto.
  python c12.py train --seed S          (writes c12_run1/seedS/)
  python c12.py select --out marking_v6_selection_v5.json
  python c12.py evaluate --selection SEL --pairs ... --out OUT.json"""
# Vendored by scripts/lane/vendor_rv2.py from do_marking_v6_20261003/c12.py (sha256 6ebc7f3177619334d480df9cd42137ff4033d719d87f16d3c3d37a4655bf02f5).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import c10
from . import c11
from .c10 import C, V, HERE, PAIRS, sha

AM = json.loads((HERE / "marking_v6_protocol_v1_amend5.json").read_text(encoding="utf-8"))
VAL = c10.VAL
CALIB = set(AM["split"]["calibration_routes"])
OUT = HERE / "c12_run1"


def cmd_train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(12)
    rng = np.random.default_rng(a.seed)
    data, gt, meta = V.load_pairs(PAIRS)
    frames = C.frames_of(data, gt)
    tr = [f for f in frames if f[2] is not None and f[3] is not None and f[4] and f[4] not in VAL and f[4] not in CALIB]
    X = torch.from_numpy(np.stack([f[2] for f in tr]))
    Y = torch.tensor([f[3] for f in tr])
    counts = np.bincount(Y.numpy(), minlength=len(C.CLASSES))
    w = 1.0 / np.maximum(counts[Y.numpy()], 1)
    print("seed", a.seed, "train frames", len(tr), "class counts", counts.tolist(), flush=True)
    c4 = json.loads((c10.M / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    col, mult = C.c4_frames(data, c4)
    cal = {"episodes": [e for e in gt["episodes"] if e["route"] in CALIB]}
    ok_frames = [f for f in frames if f[2] is not None]
    model = C.Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    out = OUT / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    for ep in range(1, C.EPOCHS + 1):
        model.train()
        order = rng.choice(len(tr), size=len(tr), replace=True, p=w / w.sum())
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            opt.zero_grad()
            loss = lossf(model(C.augment(X[b], rng)), Y[b])
            loss.backward()
            opt.step()
        torch.save(model.state_dict(), out / f"epoch{ep}.pt")
        probs = C.predict_probs(model, [f[2] for f in ok_frames])
        pk = {f"{f[0]}::{f[1]}": probs[n] for n, f in enumerate(ok_frames)}
        m = V.M4.score(C.vote(frames, C.frame_decisions(frames, pk, 0.5, col, mult)), cal)
        hist.append({"epoch": ep, "calib": m})
        print(f"seed {a.seed} epoch {ep} calib cov {m['coverage']:.3f} mr {m['macro_recall_type']:.3f} acc {m['type_accuracy']:.3f}", flush=True)
    ok = [h for h in hist if h["calib"]["coverage"] >= 0.90]
    best = max(ok or hist, key=lambda h: (h["calib"]["macro_recall_type"], h["calib"]["coverage"]))
    mp = out / f"epoch{best['epoch']}.pt"
    (out / "fit.json").write_text(json.dumps({"seed": a.seed, "epoch": best["epoch"], "model": str(mp.resolve()).replace("\\", "/"), "model_sha256": sha(mp),
                                              "calib": best["calib"], "history": hist, "train_frames": len(tr), "class_counts": counts.tolist(),
                                              "amend_sha256": sha(HERE / "marking_v6_protocol_v1_amend5.json"), "script_sha256": sha(__file__)}, indent=1) + "\n",
                                  encoding="utf-8")
    print("BEST seed", a.seed, "epoch", best["epoch"], {k: round(v, 3) for k, v in best["calib"].items() if isinstance(v, float)})


class EnsEngine(c11.Engine):
    def pk(self, prm):
        key = prm["model_sha256"] if "models" not in prm else "|".join(m["model_sha256"] for m in prm["models"])
        if key not in self.probs:
            if "models" not in prm:
                return super().pk(prm)
            acc = None
            for m in prm["models"]:
                if sha(m["model"]) != m["model_sha256"]:
                    raise ValueError("model hash mismatch")
                p = C.predict_probs(C.load_model(m["model"]), [self.frames[i][2] for i in self.idx])
                acc = p if acc is None else acc + p
            acc = acc / len(prm["models"])
            self.probs[key] = {f"{self.frames[i][0]}::{self.frames[i][1]}": acc[n] for n, i in enumerate(self.idx)}
        return self.probs[key]


def cmd_select(a):
    o = HERE / a.out
    if o.exists():
        raise SystemExit("exists")
    data, gt, meta = V.load_pairs(PAIRS)
    eps = gt["episodes"]
    tr = [e for e in eps if e["route"] not in VAL and e["route"] not in CALIB]
    trall = [e for e in eps if e["route"] not in VAL]
    cal = [e for e in eps if e["route"] in CALIB]
    va = [e for e in eps if e["route"] in VAL]
    sc = lambda p, ee: V.M4.score(p, {"episodes": ee})
    eng = EnsEngine(data)
    fits = [json.loads((OUT / f"seed{s}" / "fit.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]
    c4 = json.loads((c10.M / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    models = [{"model": f["model"], "model_sha256": f["model_sha256"]} for f in fits]
    taus = []
    for tau in C.TAUS:
        p, _ = eng.run({"models": models, "tau": tau, "c4": c4, "f_min": 0.0}, veto=False)
        taus.append((tau, sc(p, cal)))
    okt = [t for t in taus if t[1]["coverage"] >= 0.90]
    tau = max(okt or taus, key=lambda t: (t[1]["macro_recall_type"] if okt else t[1]["coverage"], t[1]["coverage"]))[0]
    print("ensemble calib per tau", [(t, round(m["coverage"], 3), round(m["macro_recall_type"], 3)) for t, m in taus], "-> tau", tau, flush=True)
    vf = []
    for fm in (0.2, 0.3, 0.4):
        prm = {"models": models, "tau": tau, "c4": c4, "f_min": fm}
        p, n = eng.run(prm, True)
        vf.append({"params": prm, "train": sc(p, tr), "train_incl_calib": sc(p, trall), "val": sc(p, va), "vetoed": n, "_pred": p})
        print("C12 f_min", fm, "TRAIN", {k: round(x, 3) for k, x in vf[-1]["train"].items() if isinstance(x, float)},
              "VAL", {k: round(x, 3) for k, x in vf[-1]["val"].items() if isinstance(x, float)}, flush=True)
    ok = [f for f in vf if f["train"]["coverage"] >= 0.90]
    c12 = max(ok or vf, key=lambda f: (f["train"]["macro_recall_type"] if ok else f["train"]["coverage"], f["train"]["coverage"]))
    s4 = json.loads((HERE / "marking_v6_selection_v4.json").read_text(encoding="utf-8"))
    p11, n11 = eng.run(s4["params"], True)
    per = {"C11": {"params": s4["params"], "train": sc(p11, trall), "val": sc(p11, va), "vetoed": n11, "_pred": p11}, "C12": c12}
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
    sel = {"schema": "quan-marking-v6-selection-v5", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "params": s["params"], "per_candidate": per, "ensemble_tau_calibration": taus, "inputs": meta,
           "town13_allowed": bool(s["val"]["type_accuracy"] >= 0.95 and s["val"]["coverage"] >= 0.90),
           "file_sha256": {p: sha(HERE / p) for p in ("marking_v6_protocol_v1_amend5.json", "c10.py", "c11.py", "c12.py")},
           "town13_frames_rendered_before": 0}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("SELECTED", tied[0], "town13_allowed", sel["town13_allowed"])


def cmd_evaluate(a):
    sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    if sel.get("status") != "frozen":
        raise SystemExit("not frozen")
    data, gt, meta = V.load_pairs(a.pairs)
    pred, n = EnsEngine(data).run(sel["params"], True)
    res = {"all": V.M4.score(pred, gt)}
    for key in ("route", "side"):
        for v in sorted({e[key] for e in gt["episodes"]}):
            res[f"{key}={v}"] = V.M4.score(pred, {"episodes": [e for e in gt["episodes"] if e[key] == v]})
    o = Path(a.out)
    if o.exists():
        raise SystemExit("exists")
    o.write_text(json.dumps({"schema": "quan-marking-v6-metrics-v1", "selection_sha256": sha(a.selection), "inputs": meta, "vetoed": n, "strata": res,
                             "unknown_reasons": Counter(p["reason"] for p in pred.values() if p["type"] is None), "predictions": pred}) + "\n", encoding="utf-8")
    for k, v in res.items():
        print(f"{k:18s} n={v['frames_gt']:5d} cov={v['coverage']:.3f} acc={v['type_accuracy']:.3f} rec={v['recall']} mult={v['multiplicity_accuracy']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--selection", required=True); e.add_argument("--pairs", nargs="+", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"train": cmd_train, "select": cmd_select, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
