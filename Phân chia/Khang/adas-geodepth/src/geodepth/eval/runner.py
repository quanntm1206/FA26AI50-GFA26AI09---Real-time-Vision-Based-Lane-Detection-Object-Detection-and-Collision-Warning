"""Shared evaluator: fit every method, predict on one split, score all methods on the common answered set."""
from __future__ import annotations

import numpy as np

from geodepth.depth.base import build_method

from .bootstrap import paired_bootstrap
from .metrics import binned_metrics, distance_metrics

FIT_EXTRA_SPLITS = ("holdout",)  # early-stopping data, never an evaluation split


def evaluate(rows, methods, *, split_field, fit_splits, eval_split, bins, baseline, primary="abs_rel",
             class_filter=None):
    allowed = set(fit_splits) | set(FIT_EXTRA_SPLITS)
    if eval_split in allowed:
        raise ValueError(f"eval split {eval_split!r} overlaps the fit splits")
    fit_rows = [r for r in rows if r.get(split_field) in allowed]
    ev = [r for r in rows if r.get(split_field) == eval_split and r.get("eval_vehicle")
          and (class_filter is None or r["kitti_class"] in class_filter)]
    gt = np.array([r["gt_nearest_m"] for r in ev], float)
    preds, sigmas, states = {}, {}, {}
    for cfg in methods:
        label = cfg.get("label", cfg["method"])
        m = build_method({k: v for k, v in cfg.items() if k != "label"})
        m.fit(fit_rows)
        preds[label], sigmas[label] = m.predict(ev)
        states[label] = m.state()
    answered = np.all([np.isfinite(p) for p in preds.values()], axis=0) if preds else np.zeros(len(ev), bool)
    classes = np.array([r["kitti_class"] for r in ev])
    out = {"common_n": int(answered.sum()), "n_eval_rows": len(ev), "primary": primary, "baseline": baseline,
           "methods": {}, "paired_vs_baseline": {}}
    for name, p in preds.items():
        pc, gc, cc = p[answered], gt[answered], classes[answered]
        out["methods"][name] = {
            "overall": distance_metrics(pc, gc),
            "own_coverage": distance_metrics(p, gt)["coverage"],
            "bins": binned_metrics(pc, gc, bins),
            "by_class": {c: distance_metrics(pc[cc == c], gc[cc == c]) for c in sorted(set(cc))},
        }

    def err(p):
        e = np.abs(p[answered] - gt[answered])
        return e / gt[answered] if primary == "abs_rel" else e

    for name, p in preds.items():
        if name != baseline and baseline in preds:
            out["paired_vs_baseline"][name] = paired_bootstrap(err(p), err(preds[baseline]))
    out["_predictions"] = {name: p.tolist() for name, p in preds.items()}
    out["_sigmas"] = {name: s.tolist() for name, s in sigmas.items()}
    out["_states"] = states
    out["_object_ids"] = [r["object_id"] for r in ev]
    out["_answered"] = answered.tolist()
    return out
