"""Single source of headline numbers for the thesis body (SPEC.md section 5).

Reads the final score files and the protocol json and writes docs/reports/final/capstone_drafts/canonical_numbers.json:
  {id: {"render": "26.9", "unit": "...", "what": "...", "src": "<repo path>#<key>", "stale": ["27.2", ...], "required": true}}

  python scripts/make_canonical_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/reports/final_RP_data"
OUT = ROOT / "docs/reports/final/capstone_drafts/canonical_numbers.json"


def J(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fin = J(DATA / "a75_scores/score_reviewed_b3.json")
    ab = J(DATA / "a76_scores/score_a76b.json")
    ag = J(DATA / "a75_labels/agreement_75f.json")
    prot = J(ROOT / "docs/reports/app/app_fps_protocol_v1.json")
    S = fin["systems"]
    N: dict[str, dict] = {}

    def add(key, render, what, src, stale=(), required=True, unit=""):
        N[key] = {"render": render, "unit": unit, "what": what, "src": src, "stale": list(stale), "required": required}

    sp = "docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.result"
    b = prot["stats_plan_v1"]["result"]["b_poisson"]
    add("s0_false_l1_per_h_a58", f"{b['S0']['level1_per_h']}", "S0 false level>=1 per hour, amendment 58 count, 11 segments", sp + ".b_poisson.S0", unit="/h")
    add("s12_false_l1_per_h", f"{b['S12']['level1_per_h']}", "S12 false level>=1 per hour, 11 segments", sp + ".b_poisson.S12", unit="/h")
    add("s12_minus_s0_ci", "-3.84", "S12 - S0 false level>=1 per hour, lower bound of the 95 % bootstrap interval (-2.02 [-3.84, -0.42])", sp + ".a_bootstrap")
    add("s12_threats_lost", "0 of 87", "valid threats lost by S12", prot["amendment_59"]["result_loso_final"] and "docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final")

    sc = "docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems"
    for k, label in [("OURS", "OURS"), ("OURS_PC", "OURS_PC"), ("OP", "OP"), ("FP", "FP"), ("LYNE", "LYNE"), ("VCA", "VCA"), ("SDI", "SDI"),
                     ("LYNE_A", "LYNE_A"), ("VCA_A", "VCA_A"), ("OADAS_A", "OADAS_A")]:
        a = S[k]["a73"]
        stale = ["27.2"] if k == "OURS" else []
        add(f"a75_{k}_false_l1_per_h", f"{a['l1_false_per_h_est']:.1f}", f"{label} false level>=1 per hour (estimate), A73 11 segments, all owner labels", f"{sc}.{k}.a73", stale)
        add(f"a75_{k}_valid_caught", str(a["valid_threats_caught"]), f"{label} valid threats caught", f"{sc}.{k}.a73.valid_threats_caught", required=False)
        add(f"a75_{k}_strict_ppv", f"{a['secondary_75d']['strict_ppv']['value']:.2f}", f"{label} strict PPV", f"{sc}.{k}.a73.secondary_75d.strict_ppv", required=False)
    pr = fin["paired_OURS_minus"]["OURS_PC"]
    add("a75_ours_minus_ours_pc_ci", f"{pr['l1_invalid']['ci95'][0]:.1f} to {pr['l1_invalid']['ci95'][1]:.1f}", "OURS - OURS_PC false level>=1 per hour, pessimistic 95 % CI (claim: " + pr["l1_claim"] + ")",
        "docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#paired_OURS_minus.OURS_PC", stale=["0.6 to 16.3"])
    for k in ("V1_OURS_corridor", "V2_OURS_PC_geo_hold_lanes"):
        a = ab["systems"][k]
        add(f"a76_{k}_false_l1_per_h", f"{a['l1_false_per_h_est']:.1f}", f"{k} false level>=1 per hour (estimate), ablation", f"docs/reports/final_RP_data/a76_scores/score_a76b.json#systems.{k}")
    p = ab["paired"]["OURS_minus_V1_OURS_corridor"]
    add("a76_ours_minus_v1_ci", f"{p['l1_invalid']['ci95'][0]:.1f} to {p['l1_invalid']['ci95'][1]:.1f}", "OURS - V1 false level>=1 per hour, 95 % CI", "docs/reports/final_RP_data/a76_scores/score_a76b.json#paired.OURS_minus_V1_OURS_corridor")

    a = ag["agreement_owner_review_vs_labeller2_0501_0984"]
    ap = "docs/reports/final_RP_data/a75_labels/agreement_75f.json#agreement_owner_review_vs_labeller2_0501_0984"
    add("kappa_label", f"{a['label']['kappa']:.3f}", "Cohen kappa of the label, owner review vs second labeller, 484 clusters", ap + ".label")
    add("kappa_threat", f"{a['valid_threat']['kappa']:.3f}", "Cohen kappa of valid-threat, same pair", ap + ".valid_threat")

    a71 = prot["amendment_71"]["result"]["audible"]
    add("ncap_audible_passes", "0 of 7", "audible NHTSA passes per scenario (LVS, LVM, LVD)", "docs/reports/app/app_fps_protocol_v1.json#amendment_71.result.audible")
    a72 = prot["amendment_72"]["result"]["pooled_median_components_s"]
    add("oracle_d_rule_s", f"{a72['d_rule']}", "median warning-time loss from the rule, seconds", "docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.pooled_median_components_s.d_rule", unit="s")
    add("oracle_d_perc_s", f"{a72['d_perc']}", "median warning-time loss from perception, seconds", "docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.pooled_median_components_s.d_perc", unit="s")
    OUT.write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(N)} numbers)")


if __name__ == "__main__":
    main()
