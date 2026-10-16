"""Collect crash_closed_loop_v1 results into crash_summary_v1.json (input for the report)."""
import json
from pathlib import Path
A = Path(__file__).parent
J = lambda p: json.loads((A / p).read_text(encoding="utf-8"))
out = {"schema": "crash-summary-v1", "rule": "E4 box-scale TTC < 3.5 s x 2 frames, no range gate, lead lane + strict corridor (runtime flags, 59a2ae4)",
       "reaction_s": 1.2, "brake_levels": [1.0, 0.4]}
for split, sets in (("test", ("highway", "ped")), ("dev", ("highway", "ped"))):
    for s in sets:
        for b in ("1.0", "0.4"):
            sc = J(f"score_{split}_{s}_b{b}.json")
            out[f"{split}_{s}_b{b}"] = {"summary": sc["summary"], "pred_mismatch_n": len(sc["pred_mismatch_gt_0.5m"]),
                                        "pred_err_mean_m": (lambda e: sum(e) / len(e) if e else None)([x["pred_err_m"] for x in sc["per_episode"] if x.get("pred_err_m") is not None])}
out["fa_carla_v2"] = J("fa_test_v2.json")
lab = json.loads(Path("/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/labels_test_a73.json").read_text(encoding="utf-8"))["totals"]
out["fa_a73_test"] = lab
t = out["test_highway_b1.0"]["summary"]["REAR_le50"]
out["gate"] = {"rear_le50_avoid": t["avoid_rate"], "rear_ok": t["avoid_rate"] >= 0.8, "fa_carla_per10": out["fa_carla_v2"]["per_10min"],
               "fa_a73_per10": lab["false_onsets_per_10min"], "fa_ok": out["fa_carla_v2"]["per_10min"] <= 1.0 and lab["false_onsets_per_10min"] <= 1.0}
out["gate"]["overall"] = "PASS" if out["gate"]["rear_ok"] and out["gate"]["fa_ok"] else "FAIL"
out["dev_select"] = {"v1": J("dev_select_v1.json")["selected_by"], "v2_after_ped_fix": J("dev_select_v2.json")["selected_by"]}
out["determinism"] = J("determinism_hw_v1.json")["all_identical"]
(A / "crash_summary_v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out["gate"], indent=1))
