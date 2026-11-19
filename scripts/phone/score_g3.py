"""Student gate G3 (phone_lane_ufld_student_protocol_v1, as quoted in app_test_protocol_v1 gates.student_G3): lane events of a run vs
the CLRNet reference run on the same A73 clip: event match rate (+-500 ms video time, same kind) >= 0.90 and no reference VIOLATION
event lost. Reuses lane_fps_stats.lane_events / _match (same matching as the phone_lane_fps G3).
  python scripts/phone/score_g3.py --ref <E_ref_clrnet800 run> --run <A3_r1 run> [--out g3.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_fps_stats as S  # noqa: E402

GATE_RATE = 0.90


def score(ref: Path, run: Path) -> dict:
    base = S.compare_events(ref, run)
    a, b = S.lane_events(ref), S.lane_events(run)
    lo, hi = base["video_span_ms"]
    a = [e for e in a if lo <= e["t_ms"] <= hi]
    b = [e for e in b if lo <= e["t_ms"] <= hi]
    _, ref_unmatched = S._match(b, a)          # reference events that no run event matches
    lost_viol = [e for e in ref_unmatched if "VIOLATION" in (e["kind"] + e["severity"]).upper()]
    out = {k: base[k] for k in ("ref", "run", "video_span_ms", "ref_events", "run_events", "matched", "match_rate")}
    out.update({"lost_violation_events": lost_viol, "gate_rate": GATE_RATE,
                "G3_pass": base["match_rate"] >= GATE_RATE and not lost_viol})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r = score(a.ref, a.run)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("ref_events", "run_events", "matched", "match_rate", "G3_pass")} | {"lost_violation": len(r["lost_violation_events"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
