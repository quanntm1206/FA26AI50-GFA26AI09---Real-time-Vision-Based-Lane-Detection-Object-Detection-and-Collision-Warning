"""C1: TTC AbsRel on common frame support + binary TTC classification."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from .io_util import gt_ttc
from .rules import _RangeKF, _lead_row, _load_runtime, _strict_bins


BANDS = ((0.0, 2.0), (2.0, 4.0), (4.0, 8.0))


def _e4_ttc_stream(tracks, risk, asg):
    from fcw_scale import FcwScale
    import sys
    from pathlib import Path
    rt = Path(__file__).resolve().parents[2] / "runtime"
    if str(rt) not in sys.path:
        sys.path.insert(0, str(rt))
    f = FcwScale(threshold_s=99.0, debounce=99, lead_source="lane+corridor-strict")
    out = {}
    for t in tracks:
        fid = t["frame_id"]
        o = f.update(fid, int(t["timestamp_ns"]), t, risk.get(fid, []), corridor_bins=_strict_bins(asg.get(fid)))
        out[fid] = o.get("ttc_scale_s")
    return out


def episode_ttc_table(gt_rows, run_dir) -> list[dict[str, Any]]:
    tracks, risk, asg = _load_runtime(run_dir)
    e4 = _e4_ttc_stream(tracks, risk, asg)
    kf = _RangeKF()
    cur = None
    rows = []
    for g in sorted(gt_rows, key=lambda r: r["t_s"]):
        fid = g["frame_id"]
        ld = _lead_row(risk.get(fid, []), _strict_bins(asg.get(fid)))
        tid = None if ld is None else str(ld.get("track_id"))
        if tid != cur:
            kf.reset()
            cur = tid
        e1 = e3 = None
        if ld is not None:
            rt = (ld.get("ttc") or {}).get("ttc_seconds")
            e1 = rt if (rt is not None and math.isfinite(rt)) else None
            sz = (ld.get("cues") or {}).get("size") or {}
            if sz.get("value_m") and sz.get("sigma_m"):
                x = kf.step(float(sz["value_m"]), float(sz["sigma_m"]))
                e3 = float(x[0] / -x[1]) if x[1] < -0.3 else None
        rows.append(
            {
                "frame_id": fid,
                "t_s": g["t_s"],
                "gt_ttc": gt_ttc(g),
                "E1": e1,
                "E3": e3,
                "E4": e4.get(fid),
            }
        )
    return rows


def summarize_c1(tables: list[list[dict[str, Any]]]) -> dict[str, Any]:
    flat = [x for t in tables for x in t if x["t_s"] >= 2.0 and x["gt_ttc"] < 50]
    ests = ("E1", "E3", "E4")
    common = [x for x in flat if all(x[e] is not None and math.isfinite(x[e]) for e in ests) and math.isfinite(x["gt_ttc"])]
    out: dict[str, Any] = {"n_frames": len(flat), "n_common": len(common), "by_estimator": {}, "bands": {}}
    for e in ests:
        own = [x for x in flat if x[e] is not None and math.isfinite(x[e]) and math.isfinite(x["gt_ttc"]) and x["gt_ttc"] > 0]
        absrel = [abs(x[e] - x["gt_ttc"]) / x["gt_ttc"] for x in own]
        out["by_estimator"][e] = {
            "n": len(own),
            "coverage": len(own) / max(1, len([x for x in flat if math.isfinite(x["gt_ttc"])])),
            "absrel_mean": float(np.mean(absrel)) if absrel else None,
        }
        # binary
        bin_metrics = {}
        for thr in (1.0, 2.0, 3.5):
            tp = fp = fn = 0
            for x in own:
                pred = x[e] < thr
                lab = x["gt_ttc"] < thr
                if pred and lab:
                    tp += 1
                elif pred and not lab:
                    fp += 1
                elif (not pred) and lab:
                    fn += 1
            prec = tp / (tp + fp) if (tp + fp) else None
            rec = tp / (tp + fn) if (tp + fn) else None
            f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec + rec)) else None
            bin_metrics[str(thr)] = {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        out["by_estimator"][e]["binary"] = bin_metrics
    for lo, hi in BANDS:
        band = [x for x in common if lo <= x["gt_ttc"] < hi]
        out["bands"][f"[{lo},{hi})"] = {
            "n": len(band),
            **{
                e: float(np.mean([abs(x[e] - x["gt_ttc"]) / x["gt_ttc"] for x in band])) if band else None
                for e in ests
            },
        }
    return out
