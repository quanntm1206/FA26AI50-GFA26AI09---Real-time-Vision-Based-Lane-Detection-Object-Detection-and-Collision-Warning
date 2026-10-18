"""P1: reaction sensitivity disclosure from ped_cf_fail_hardblock_proof (deploy lock 1.2)."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

TTC = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof")
RIE = TTC / "results" / "rie_v2"
proof = json.loads((RIE / "ped_cf_fail_hardblock_proof.json").read_text(encoding="utf-8-sig"))

episodes = []
for ep in proof.get("episodes") or []:
    cf = ep.get("cf_at_first_cross_det_by_reaction") or {}
    opens = sorted([float(k) for k, v in cf.items() if v], reverse=True)
    episodes.append({
        "episode": ep.get("episode"),
        "cf_at_first_cross_det_by_reaction": cf,
        "cf_at_first_cross_det_by_brake_r1.2": ep.get("cf_at_first_cross_det_by_brake_r1.2"),
        "opens_at_reaction_s_le": opens[0] if opens else None,
        "opens_under_deploy_1.2": bool(cf.get("1.2") or cf.get(1.2)),
        "detection_lag_vs_gt_oracle_s": ep.get("detection_lag_vs_gt_oracle_s"),
        "ceiling": ep.get("ceiling"),
        "pre_cross_person_det": ep.get("pre_cross_person_det"),
    })

out = {
    "schema": "reaction-sensitivity-disclosure-v1",
    "utc": datetime.now(timezone.utc).isoformat(),
    "question": "Which reaction budgets open A22-fail ped eps at first person det warn?",
    "deploy_reaction_s": 1.2,
    "deploy_brake": 1.0,
    "locked_no_deploy_retune": True,
    "source": "results/rie_v2/ped_cf_fail_hardblock_proof.json",
    "episodes": episodes,
    "interpretation": [
        "ep006 opens only if reaction_s<=1.0 at first det (protocol change) or earlier det",
        "ep014/015 do not open at reaction<=1.0; need earlier detection",
        "Deploy remains reaction_s=1.2; this artifact is disclosure-only",
    ],
}
(RIE / "reaction_sensitivity_disclosure_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("WROTE reaction disclosure", [(e["episode"].split("_")[0], e["opens_at_reaction_s_le"], e["opens_under_deploy_1.2"]) for e in episodes])
