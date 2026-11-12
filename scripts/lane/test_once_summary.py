"""lane_test_once_protocol_v1 summary: per-scenario CULane TEST F1, mean +- std (df 2 t-interval) over seeds for the CLRNet base
(Task 2 reports, reused), CLRNet C2 RFS and the student at ep30, plus the deployed student fp16 file.

Aggregate = from the summed per-scenario TP/FP/FN (same formula as the Task 2 finalizer), so every model is computed alike.
  python3 scripts/lane/test_once_summary.py --out docs/reports/lane/lane_test_once_v1.json
"""
import argparse
import json
import math
import statistics
from pathlib import Path

SCEN = ["normal", "crowd", "highlight", "shadow", "noline", "arrow", "curve", "cross", "night"]
ALIAS = {"hlight": "highlight"}
T975_DF2 = 4.302652729911275


def f1(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def from_finalizer(p: Path) -> dict:
    s = json.loads(p.read_text(encoding="utf-8"))["official_culane"]["scenarios"]
    return {k: (v["true_positives"], v["false_positives"], v["false_negatives"]) for k, v in s.items()}


def from_eval_subset(p: Path) -> dict:
    d = json.loads(p.read_text(encoding="utf-8"))
    return {ALIAS.get(k, k): (v["tp"], v["fp"], v["fn"]) for k, v in d.items() if isinstance(v, dict) and k != "full"}


def scores(counts: dict) -> dict:
    out = {k: (f1(*counts[k]) if k != "cross" else None) for k in SCEN if k in counts}  # crossroad: FP only (official)
    tp, fp, fn = (sum(c[i] for c in counts.values()) for i in range(3))
    out["aggregate"] = f1(tp, fp, fn)
    out["cross_fp"] = counts.get("cross", (0, 0, 0))[1]
    return out


def agg(runs: list[dict]) -> dict:
    res = {}
    for k in ["aggregate"] + SCEN:
        v = [r[k] for r in runs if r.get(k) is not None]
        if len(v) >= 2:
            m, sd = statistics.mean(v), statistics.stdev(v)
            h = T975_DF2 * sd / math.sqrt(len(v)) if len(v) == 3 else None
            res[k] = {"mean": m, "std": sd, "ci95": [m - h, m + h] if h else None, "values": v}
        elif v:
            res[k] = {"mean": v[0], "values": v}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-root", type=Path, default=Path("/mnt/e/FA26AI71_Quan/artifacts/experiments"))
    ap.add_argument("--rfs-root", type=Path, default=Path("/mnt/d/FA26AI71_lane_curve/artifacts/experiments"))
    ap.add_argument("--student-root", type=Path, default=Path("/mnt/d/FA26AI71_lane_student/test_once"))
    a = ap.parse_args()
    seeds = (17, 29, 43)
    base = [scores(from_finalizer(a.base_root / f"clrnet_confirm_seed{s}/finalization/test_evaluation_report.json")) for s in seeds]
    rfs = [scores(from_finalizer(a.rfs_root / f"clrnet_rfs_seed{s}/finalization/test_evaluation_report.json")) for s in seeds]
    stu = [scores(from_eval_subset(a.student_root / f"student_s{s}_ep30/test_eval.json")) for s in seeds]
    dep = scores(from_eval_subset(a.student_root / "student_deployed_fp16/test_eval.json"))
    rep = {"protocol": "docs/reports/lane/lane_test_once_protocol_v1.json", "split": "CULane test (once)",
           "base_clrnet": agg(base), "rfs_clrnet": agg(rfs), "student_ep30": agg(stu), "student_deployed_fp16": dep,
           "rfs_minus_base_mean": {k: agg(rfs)[k]["mean"] - agg(base)[k]["mean"] for k in ["aggregate"] + SCEN if k != "cross"}}
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["rfs_minus_base_mean"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
