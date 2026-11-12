"""Gate of week job L1_s<seed> (student 640x256): prints one JSON object for scripts/weekly/autopilot.py.

pass = VAL full F1 of the best saved epoch >= 0.755368 (phone_lane_ufld_student_protocol_v1, amendment 2026-11-12).
  python scripts/lane/week_gate_student640.py --seed 17
"""
import argparse
import json
from pathlib import Path

THRESHOLD = 0.755368


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--results", type=Path, default=Path("D:/FA26AI71_lane_student/results"))
    a = ap.parse_args()
    p = a.results / f"w640_seed{a.seed}_summary.json"
    if not p.exists():
        print(json.dumps({"pass": False, "metric": "val_full_f1", "value": None, "threshold": THRESHOLD, "error": f"missing {p}"}))
        return 0
    s = json.loads(p.read_text())
    v = float(s["val_full_f1"])
    out = {"pass": v >= THRESHOLD, "metric": "val_full_f1", "value": v, "threshold": THRESHOLD, "best_epoch": s["best_epoch"],
           "val_curve_f1": s["val_curve_f1"], "qdq_u16_pc_clean_val_full_f1": (s.get("qdq_val_clean") or {}).get("full_f1"),
           "summary": str(p)}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
