"""Write labels_v2.json for the 86 onsets of onsets_fcwa73v2.json (labels from visual inspection of tiles_fcwa73v2, Claude, 2026-10-16),
then compute totals. Categories for FALSE: FAR (tiny distant box), ADJ (adjacent-lane / oncoming / overtaken vehicle at image edge),
PARKED (parked roadside), BESIDE (two-wheeler beside ego while queued)."""
import json
A = "/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016"
UNCLEAR = {7: "approaching car at junction", 11: "scooter crossing ahead at junction", 14: "scooter turning across ahead",
           24: "closing on scooter stopping at red light", 25: "same", 26: "same",
           33: "crossing two-wheelers at busy junction", 34: "same", 35: "same", 36: "same", 37: "same", 38: "oncoming scooter at junction",
           44: "following a scooter closely in lane", 45: "same", 46: "same", 58: "closing on car stopping at red light", 84: "closing on car queued at red light"}
FALSE = {"FAR": [0, 1, 2, 3, 4, 5, 6, 20, 21, 22, 23, 27, 28, 30, 31, 32, 39, 40, 41, 42, 43, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 59, 60, 61, 63, 65, 66,
                 68, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 83],
         "ADJ": [13, 15, 16, 19, 29, 52, 62, 64, 67, 69, 70, 81, 82, 85],
         "PARKED": [8, 9, 10, 12],
         "BESIDE": [17, 18]}
ons = [o for c in json.load(open(f"{A}/onsets_fcwa73v2.json"))["clips"] for o in c["onsets"]]
lab = {}
for k, v in UNCLEAR.items():
    lab[k] = {"label": "UNCLEAR", "note": v}
for cat, ids in FALSE.items():
    for k in ids:
        assert k not in lab, k
        lab[k] = {"label": "FALSE", "category": cat}
assert sorted(lab) == list(range(len(ons))), (len(ons), sorted(set(range(len(ons))) - set(lab)))
rows = [{"idx": i, "frame_id": o["frame_id"], "ttc_scale_s": o["ttc_scale_s"], **lab[i]} for i, o in enumerate(ons)]
minutes = sum(c["minutes"] for c in json.load(open(f"{A}/onsets_fcwa73v2.json"))["clips"])
tot = {"minutes": round(minutes, 2), "onsets": len(rows), "TRUE_HAZARD": sum(r["label"] == "TRUE_HAZARD" for r in rows),
       "UNCLEAR": sum(r["label"] == "UNCLEAR" for r in rows), "FALSE": sum(r["label"] == "FALSE" for r in rows),
       "false_by_category": {c: len(v) for c, v in FALSE.items()}}
tot["false_onsets_per_10min"] = tot["FALSE"] / minutes * 10
tot["false_onsets_per_10min_if_unclear_false"] = (tot["FALSE"] + tot["UNCLEAR"]) / minutes * 10
tot["decision"] = "NOT deployable by default (FALSE onsets > 1 per 10 min)" if tot["false_onsets_per_10min"] > 1 else "within threshold"
json.dump({"schema": "fcw-a73-onset-labels-v2", "labeller": "Claude (visual, onset frame + frame 1 s before, lead box drawn)", "totals": tot, "onsets": rows},
          open(f"{A}/labels_v2.json", "w"), indent=1)
print(json.dumps(tot, indent=1))
