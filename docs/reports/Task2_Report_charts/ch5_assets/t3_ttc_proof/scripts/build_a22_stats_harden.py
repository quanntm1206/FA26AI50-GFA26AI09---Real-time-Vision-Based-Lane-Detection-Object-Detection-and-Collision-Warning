"""Bootstrap + LOO harden for A22 vs A4 from existing per-episode booleans."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import random

TTC = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof")
RIE = TTC / "results" / "rie_v2"

def load(name: str):
    return json.loads((RIE / name).read_text(encoding="utf-8-sig"))

ped = load("a22_holdout_ped14.json")
per = ped.get("per_episode") or (load("a22_holdout_sandwich.json").get("ped14") or {}).get("per_episode") or []
a4 = [bool(e.get("A4")) for e in per]
a22 = [bool(e.get("A22")) for e in per]
n = len(a4)
assert n == len(a22) and n > 0

def rate(xs):
    return sum(xs) / len(xs)

diff = rate(a22) - rate(a4)
rng = random.Random(17)
boots = []
for _ in range(5000):
    idx = [rng.randrange(n) for _ in range(n)]
    boots.append(sum(a22[i] for i in idx) / n - sum(a4[i] for i in idx) / n)
boots.sort()
lo = boots[int(0.025 * len(boots))]
hi = boots[int(0.975 * len(boots))]

loo = []
for i in range(n):
    a4_ = a4[:i] + a4[i + 1 :]
    a22_ = a22[:i] + a22[i + 1 :]
    loo.append({
        "left_out": per[i].get("episode"),
        "rate_A4": rate(a4_),
        "rate_A22": rate(a22_),
        "diff": rate(a22_) - rate(a4_),
    })

out = {
    "schema": "a22-stats-harden-v1",
    "utc": datetime.now(timezone.utc).isoformat(),
    "n": n,
    "rate_A4": rate(a4),
    "rate_A22": rate(a22),
    "diff_A22_minus_A4": diff,
    "bootstrap": {
        "n_boot": 5000,
        "seed": 17,
        "diff_ci95": [lo, hi],
        "note": "Episode-level resample; small-n disclosure only",
    },
    "loo": loo,
    "paired": ped.get("paired"),
    "claim_strength": "Moderate",
    "do_not_upgrade_to_strong": True,
    "reason": "n=14; McNemar p=0.25; bootstrap CI for disclosure not confirmatory",
}
(RIE / "a22_stats_harden_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("WROTE a22_stats_harden_v1.json", "diff", diff, "ci", [lo, hi])
