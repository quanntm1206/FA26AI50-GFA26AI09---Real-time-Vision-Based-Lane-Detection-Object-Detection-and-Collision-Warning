"""P1 metrics on an episodes jsonl (carla_build_eval_input output) + its eval.json:
lead coverage and lead-gap AbsRel in GT gap bins, plus TOO_CLOSE F1 with predicted range (from eval.json).
Usage: python p1_metrics.py <episodes.jsonl> <eval.json>  -> prints JSON. Offline research only."""

# Copied from E:/FA26AI71_Quan/artifacts/risk/safe_gap_20261013/p1_metrics.py

import json, sys
import numpy as np


def metrics(episodes_path: str, eval_path: str) -> dict:
    rows = [json.loads(l) for l in open(episodes_path, encoding="utf-8")]
    ev = json.load(open(eval_path, encoding="utf-8"))
    out = {"n_frames": len(rows), "f1_too_close_pred_range": ev["too_close_pred_range"]["f1"],
           "precision_pred": ev["too_close_pred_range"]["precision"], "recall_pred": ev["too_close_pred_range"]["recall"],
           "coverage_all": ev["too_close_pred_range"].get("coverage"), "bins": {}}
    for lo, hi in ((0, 40), (40, 80), (0, 20), (20, 40)):
        sel = [r for r in rows if r.get("gt_gap_m") is not None and lo <= r["gt_gap_m"] < hi]
        cov = [r for r in sel if r.get("pred_range_m") is not None]
        rel = [abs(r["pred_range_m"] - r["gt_gap_m"]) / r["gt_gap_m"] for r in cov if r["gt_gap_m"] > 0.5]
        out["bins"][f"{lo}-{hi}"] = {"n": len(sel), "coverage": round(len(cov) / len(sel), 4) if sel else None,
                                     "absrel_p50": round(float(np.median(rel)), 4) if rel else None,
                                     "absrel_p95": round(float(np.percentile(rel, 95)), 4) if rel else None}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episodes", help="episodes.jsonl from carla_build_eval_input")
    ap.add_argument("eval_json", help="eval.json from carla_safe_gap_eval")
    args = ap.parse_args()
    print(json.dumps(metrics(args.episodes, args.eval_json), indent=1))
