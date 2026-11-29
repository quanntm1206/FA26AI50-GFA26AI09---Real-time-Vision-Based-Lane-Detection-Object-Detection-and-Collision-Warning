"""labels for onsets_test_a73.json (crash_closed_loop_v1 A73 TEST, rule thr 3.5 / strict corridor lead), visual inspection of tiles_test_a73
by Claude 2026-10-17, written before totals. Same categories as labels_v2_make.py."""
import json
from scipy.stats import chi2
A = "/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016"
UNCLEAR = {0: "scooter ahead in a narrow junction", 12: "closing on a bus ahead in lane", 14: "truck crossing at a wide junction",
           15: "car crossing/turning ahead at junction", 16: "truck turning across ahead", 17: "car crossing ahead at junction",
           21: "car ahead in lane, queue at red light", 22: "same lead, closing on the stopping car", 23: "motorcycle crossing ahead at junction",
           24: "car turning across ahead"}
FALSE = {"FAR": [1, 4, 5, 7, 9, 10, 11, 13, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31], "ADJ": [2, 3, 6], "PARKED": [8]}
clips = json.load(open(f"{A}/onsets_test_a73.json"))["clips"]
ons = [o for c in clips for o in c["onsets"]]
lab = {k: {"label": "UNCLEAR", "note": v} for k, v in UNCLEAR.items()}
for cat, ids in FALSE.items():
    for k in ids:
        assert k not in lab, k
        lab[k] = {"label": "FALSE", "category": cat}
assert sorted(lab) == list(range(len(ons))), sorted(set(range(len(ons))) - set(lab))
minutes = sum(c["minutes"] for c in clips)
ci = lambda k: [chi2.ppf(0.025, 2 * k) / 2 / minutes * 10 if k else 0.0, chi2.ppf(0.975, 2 * k + 2) / 2 / minutes * 10]
nf = sum(1 for v in lab.values() if v["label"] == "FALSE"); nu = sum(1 for v in lab.values() if v["label"] == "UNCLEAR")
tot = {"minutes": round(minutes, 2), "onsets": len(ons), "per_clip": [len(c["onsets"]) for c in clips], "TRUE_HAZARD": 0, "UNCLEAR": nu, "FALSE": nf,
       "false_by_category": {c: len(v) for c, v in FALSE.items()}, "false_onsets_per_10min": nf / minutes * 10, "false_ci95_per_10min": ci(nf),
       "false_plus_unclear_per_10min": (nf + nu) / minutes * 10, "fpu_ci95_per_10min": ci(nf + nu)}
json.dump({"schema": "fcw-a73-onset-labels-test-v1", "labeller": "Claude (single labeller, visual)", "rule": "thr 3.5, no R gate, lead lane+corridor-strict",
           "totals": tot, "onsets": [{"idx": i, "frame_id": o["frame_id"], **lab[i]} for i, o in enumerate(ons)]}, open(f"{A}/labels_test_a73.json", "w"), indent=1)
print(json.dumps(tot, indent=1))
