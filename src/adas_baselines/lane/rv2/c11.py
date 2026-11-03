"""C11 (marking_v6_protocol_v1_amend4.json): frozen C9 model + C4 multiplicity gate + paint-fraction veto.
  python c11.py select --out marking_v6_selection_v4.json"""
# Vendored by scripts/lane/vendor_rv2.py from do_marking_v6_20261003/c11.py (sha256 de75d6740d8f8cf224828cbd3b6711e7c6be94e6130617f984b9c3bff9ec42dd).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from . import c10
from .c10 import C, V, HERE, M, PAIRS, sha

AM = json.loads((HERE / "marking_v6_protocol_v1_amend4.json").read_text(encoding="utf-8"))
VAL = c10.VAL
FMIN = [0.2, 0.3, 0.4, 0.5]


class Engine:
    """Per-dataset cache: CNN probs per model, C4 colour/multiplicity, paint fraction + rule decision per frame."""

    def __init__(self, data):
        self.data = data
        self.frames = C.frames_of(data, {"episodes": []})
        self.idx = [i for i, f in enumerate(self.frames) if f[2] is not None]
        self.probs = {}
        self.c4 = None
        self.rule = {}

    def pk(self, prm):
        if prm["model_sha256"] not in self.probs:
            if sha(prm["model"]) != prm["model_sha256"]:
                raise ValueError("model hash mismatch")
            p = C.predict_probs(C.load_model(prm["model"]), [self.frames[i][2] for i in self.idx])
            self.probs[prm["model_sha256"]] = {f"{self.frames[i][0]}::{self.frames[i][1]}": p[n] for n, i in enumerate(self.idx)}
        return self.probs[prm["model_sha256"]]

    def c4frames(self, c4):
        if self.c4 is None:
            self.c4 = C.c4_frames(self.data, c4)
        return self.c4

    def rule_of(self, k, c4):
        if k not in self.rule:
            tag, key = k.split("::", 1)
            d = dict(self.data)[tag]
            i = int(self._pos(tag)[key])
            g, yl, st, xo = d["gray1"][i], d["yellow1"][i], str(d["status1"][i]), float(d["xobs1"][i][1])
            self.rule[k] = (c10.paint_fraction(g, xo, c4), V.frame_decision_c2(g, yl, st, xo, c4, track=True))
        return self.rule[k]

    _posc = {}

    def _pos(self, tag):
        if tag not in self._posc:
            self._posc[tag] = {str(k): n for n, k in enumerate(dict(self.data)[tag]["keys1"])}
        return self._posc[tag]

    def run(self, prm, veto=True):
        col, mult = self.c4frames(prm["c4"])
        fd = C.frame_decisions(self.frames, self.pk(prm), prm["tau"], col, mult)
        n = 0
        if veto:
            for k in list(fd):
                if fd[k].get("type") == "solid":
                    f, r = self.rule_of(k, prm["c4"])
                    if f is not None and f < prm["f_min"]:
                        n += 1
                        fd[k] = ({"type": r["type"], "multiplicity": r["multiplicity"], "color": r["color"], "reason": None} if r.get("type")
                                 else {"type": None, "reason": "SOLID_VETO_LOW_PAINT"})
        return C.vote(self.frames, fd), n


def cmd_select(a):
    o = HERE / a.out
    if o.exists():
        raise SystemExit("exists")
    data, gt, meta = V.load_pairs(PAIRS)
    eps = gt["episodes"]
    tr = [e for e in eps if e["route"] not in VAL]
    va = [e for e in eps if e["route"] in VAL]
    sc = lambda p, ee: V.M4.score(p, {"episodes": ee})
    eng = Engine(data)
    s3 = json.loads((HERE / "marking_v6_selection_v3.json").read_text(encoding="utf-8"))
    f9 = json.loads((HERE / "c9_run1" / "c9_fit_v1.json").read_text(encoding="utf-8"))
    m9 = str((HERE / "c9_run1" / Path(f9["model"]).name).resolve()).replace("\\", "/")
    c7p = s3["per_candidate"]["C7"]["params"]
    c10p = s3["per_candidate"]["C10"]["params"]
    per = {}
    for name, prm, veto in (("C7", c7p, False), ("C10", c10p, True)):
        p, n = eng.run(prm, veto)
        per[name] = {"params": prm, "train": sc(p, tr), "val": sc(p, va), "vetoed": n, "_pred": p}
    fits = []
    for fm in FMIN:
        prm = {"model": m9, "model_sha256": f9["model_sha256"], "tau": f9["tau"], "c4": f9["c4"], "f_min": fm}
        p, n = eng.run(prm, True)
        fits.append({"params": prm, "train": sc(p, tr), "val": sc(p, va), "vetoed": n, "_pred": p})
        print("C11 f_min", fm, "vetoed", n, "TRAIN", {k: round(x, 3) for k, x in fits[-1]["train"].items() if isinstance(x, float)},
              "VAL", {k: round(x, 3) for k, x in fits[-1]["val"].items() if isinstance(x, float)}, flush=True)
    ok = [f for f in fits if f["train"]["coverage"] >= 0.90]
    per["C11"] = max(ok or fits, key=lambda f: (f["train"]["macro_recall_type"] if ok else f["train"]["coverage"], f["train"]["coverage"]))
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
    sel = {"schema": "quan-marking-v6-selection-v4", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "engine": "C7" if tied[0] == "C7" else "C10", "params": s["params"], "per_candidate": per, "inputs": meta,
           "town13_allowed": bool(s["val"]["type_accuracy"] >= 0.95 and s["val"]["coverage"] >= 0.90),
           "file_sha256": {p: sha(HERE / p) for p in ("marking_v6_protocol_v1_amend4.json", "c10.py", "c11.py", "c9_run1/c9_fit_v1.json")},
           "town13_frames_rendered_before": 0}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("SELECTED", tied[0], "town13_allowed", sel["town13_allowed"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_select(a)


if __name__ == "__main__":
    main()
