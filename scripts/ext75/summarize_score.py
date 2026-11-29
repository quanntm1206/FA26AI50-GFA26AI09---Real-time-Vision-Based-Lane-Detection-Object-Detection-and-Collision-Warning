"""amendment 75: compact table of score_all.py output (A73 owner-label metrics + paired claims).

  python scripts/ext75/summarize_score.py E:/week_runs/a75/score_half1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def f(x, n=1):
    return "" if x is None else f"{x:.{n}f}"


def main() -> int:
    d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print("system      tier      h     l1 false/h pess [CI]      opt    est   aud pess  opt   est   valid  PPV_pess  strictPPV  nuis/h_est (flag/n)")
    for k, v in d["systems"].items():
        a = v.get("a73")
        if not a:
            continue
        sec = a.get("secondary_75d", {})
        nu = sec.get("nuisance", {})
        lp = a["l1_false_per_h_pess"]
        print(f"{k:11s} {v['tier']:8s} {a['hours']:5.2f}  {f(lp['value']):>6s} [{f(lp['poisson95'][0])}-{f(lp['poisson95'][1])}]"
              f"  {f(a['l1_false_per_h_opt']['value']):>6s} {f(a.get('l1_false_per_h_est')):>6s}"
              f"  {f(a['aud_false_per_h_pess']['value']):>6s} {f(a['aud_false_per_h_opt']['value']):>5s} {f(a.get('aud_false_per_h_est')):>5s}"
              f"  {a['valid_threats_caught']:>5d}  {f(a['l1_ppv_pess']['value'], 2):>6s}"
              f"  {f((sec.get('strict_ppv') or {}).get('value'), 2):>6s}"
              f"  {f(nu.get('per_h_est')):>6s} ({nu.get('flagged', '')}/{nu.get('labelled_new_clusters', '')})")
    for key in ("paired_OURS_minus_est", "paired_PHONE_OURS_minus", "paired_OURS_PC_minus_tierB"):
        if key not in d:
            continue
        print(f"\n{key}")
        for k, v in d[key].items():
            if "l1_est_diff_ci95" in v:
                print(f"  {k:11s} l1 {v['l1_claim']:26s} {[round(x, 1) for x in v['l1_est_diff_ci95']]}  aud {v['aud_claim']:26s} "
                      f"{[round(x, 1) for x in v['aud_est_diff_ci95']]}")
            else:
                print(f"  {k:11s} l1 pess {round(v['l1_invalid']['point'], 1)} {[round(x, 1) for x in v['l1_invalid']['ci95']]}  opt "
                      f"{round(v['l1_invalid_opt']['point'], 1)} {[round(x, 1) for x in v['l1_invalid_opt']['ci95']]}  valid diff "
                      f"{v['valid_caught_diff']['point']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
