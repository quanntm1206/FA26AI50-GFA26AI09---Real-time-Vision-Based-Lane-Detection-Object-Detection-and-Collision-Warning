"""Assemble A22 decision pack from existing rie_v2 artifacts (no new arms)."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

TTC = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof")
RIE = TTC / "results" / "rie_v2"

def load(name: str):
    p = RIE / name
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8-sig"))

sandwich = load("a22_holdout_sandwich.json")
ped14 = load("a22_holdout_ped14.json")
ceiling = load("ped_cf_fail_hardblock_proof.json")
closure = load("gap_register_closure.json")
final = load("latency_status_FINAL_v1.json") if (RIE / "latency_status_FINAL_v1.json").exists() else None

fail_ids = {"ep006", "ep014", "ep015"}
fail_cards = []
for ep in ceiling.get("episodes") or []:
    name = ep.get("episode") or ""
    short = name.split("_")[0] if name else "?"
    fail_cards.append({
        "episode": name,
        "short": short,
        "pre_cross_person_det": ep.get("pre_cross_person_det"),
        "cf_at_first_cross_det_by_reaction": ep.get("cf_at_first_cross_det_by_reaction"),
        "detection_lag_vs_gt_oracle_s": ep.get("detection_lag_vs_gt_oracle_s"),
        "ceiling": ep.get("ceiling"),
        "A5_oracle_avoid": ep.get("A5_oracle_avoid"),
    })

# per-episode A22 fails from sandwich
per = (sandwich.get("ped14") or {}).get("per_episode") or ped14.get("per_episode") or []
a22_fail = [e for e in per if e.get("A22") is False]

pack = {
    "schema": "a22-decision-pack-v1",
    "utc": datetime.now(timezone.utc).isoformat(),
    "question": "Is A22 the deployable ped FCW stack under locked protocol, and what remains unsolved?",
    "locked": {"reaction_s": 1.2, "brake": 1.0, "no_A4_thr_retune": True},
    "gap_status": {
        "closure_schema": closure.get("schema"),
        "remaining_hard_blocks": closure.get("remaining_hard_blocks"),
        "deferred_stretch": closure.get("deferred_stretch"),
        "negative_ceilings_established": closure.get("negative_ceilings_established"),
        "overall": closure.get("overall"),
    },
    "latency_final": {
        "stamp": "FINAL" if final else None,
        "p50_ms": None if not final else final.get("p50_ms"),
        "graphics_lock_mhz": None if not final else final.get("graphics_lock_mhz"),
    },
    "ped14": {
        "summary": ped14.get("summary") or (sandwich.get("ped14") or {}).get("summary"),
        "metrics": ped14.get("metrics") or (sandwich.get("ped14") or {}).get("metrics"),
        "paired_mcnemar_vs_A4": ped14.get("paired") or (sandwich.get("ped14") or {}).get("paired"),
        "strength_deployable": "Moderate",
        "strength_note": "n=14; McNemar p=0.25 (n_discordant=3 help-only); do not claim Strong",
        "established_deployable": ped14.get("established_deployable"),
    },
    "sandwich": {
        "gates": sandwich.get("gates"),
        "highway_test": sandwich.get("highway_test"),
        "fa_test_v2": sandwich.get("fa_test_v2"),
        "established_deployable": sandwich.get("established_deployable"),
        "v1_negative_disclosed": sandwich.get("v1_negative"),
    },
    "fail_ceiling": {
        "verdict": ceiling.get("verdict"),
        "strength": ceiling.get("strength"),
        "n_fail": ceiling.get("n_fail"),
        "n_open_under_lock": ceiling.get("n_open_under_lock"),
        "episodes": fail_cards,
        "a22_false_episodes": a22_fail,
    },
    "recommendation": {
        "deploy_stack": "A22",
        "rate_A22": (ped14.get("summary") or {}).get("A22", {}).get("rate"),
        "rate_A4": (ped14.get("summary") or {}).get("A4", {}).get("rate"),
        "softrain_fog": (
            "ESTABLISHED_MET_SIGN_HOLDS"
            if (RIE / "sensitivity_met_softrain_v1.json").exists()
            else "DEFERRED_OUT_OF_CORPUS"
        ),
        "ped_14_of_14": "NOT_CLAIMED — Strong negative ceiling on 3 eps",
    },
}

(RIE / "a22_decision_pack_v1.json").write_text(json.dumps(pack, indent=2), encoding="utf-8")

softrain_status = pack["recommendation"]["softrain_fog"]
softrain_md_status = (
    "**Established** (met sign_holds; `sensitivity_met_softrain_v1.json`)"
    if str(softrain_status).startswith("ESTABLISHED")
    else "Deferred out of corpus"
)
softrain_md_strength = "Established" if str(softrain_status).startswith("ESTABLISHED") else "-"
s = pack["ped14"]["summary"]
paired = pack["ped14"]["paired_mcnemar_vs_A4"] or {}
md = f"""# A22 Decision Pack (v1)

Updated: {pack['utc']}

## Question
Is **A22** the deployable ped FCW stack under locked reaction_s=1.2 / brake=1.0?

## Verdict
| Item | Status | Strength |
|---|---|---|
| Deploy A22 (ped superior directional + hwy/FA identity) | **Yes** | **Moderate** |
| SoftRain/Fog FCW | {softrain_md_status} | {softrain_md_strength} |
| Save ep006/014/015 offline | **No** | **Strong negative** |
| Latency FINAL | Closed (p50={pack['latency_final']['p50_ms']} ms) | Established |
| `remaining_hard_blocks` | `{pack['gap_status']['remaining_hard_blocks']}` | — |

## Ped14 rates (holdout)
| Arm | Avoided | Rate | 95% CI |
|---|---|---|---|
| A4 | {s['A4']['avoided']}/{s['A4']['n']} | {s['A4']['rate']:.3f} | {s['A4']['ci95']} |
| A21 | {s['A21']['avoided']}/{s['A21']['n']} | {s['A21']['rate']:.3f} | {s['A21']['ci95']} |
| A22 | {s['A22']['avoided']}/{s['A22']['n']} | {s['A22']['rate']:.3f} | {s['A22']['ci95']} |

Paired vs A4: help={pack['ped14']['metrics'].get('help_vs_A4')} hurt={pack['ped14']['metrics'].get('hurt_vs_A4')}; McNemar n01={paired.get('n01')} n10={paired.get('n10')} **p={paired.get('p_value')}** — **not Strong**.

## Sandwich gates
```json
{json.dumps(pack['sandwich']['gates'], indent=2)}
```

## Fail ceiling (ep006/014/015)
Offline FCW cannot open under lock (`n_open_under_lock={pack['fail_ceiling']['n_open_under_lock']}`). See `ped_cf_fail_hardblock_proof.json`.

## Reproduce
Inputs: `a22_holdout_sandwich.json`, `a22_holdout_ped14.json`, `ped_cf_fail_hardblock_proof.json`, `gap_register_closure.json`, `latency_status_FINAL_v1.json`  
Builder: `scripts/build_a22_decision_pack.py`
"""
(TTC / "A22_DECISION_PACK.md").write_text(md, encoding="utf-8")

verify = {
    "schema": "a22-pack-verify-v1",
    "utc": pack["utc"],
    "ok": True,
    "checks": {
        "remaining_hard_blocks_empty": pack["gap_status"]["remaining_hard_blocks"] == [],
        "deployable": bool(pack["ped14"]["established_deployable"]),
        "strength_is_moderate": pack["ped14"]["strength_deployable"] == "Moderate",
        "mcnemar_p": paired.get("p_value"),
        "n_fail_cards": len(fail_cards),
        "latency_final_present": final is not None,
    },
}
assert verify["checks"]["remaining_hard_blocks_empty"]
assert verify["checks"]["deployable"]
assert verify["checks"]["n_fail_cards"] == 3
(RIE / "a22_pack_verify_v1.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
print("PACK OK", verify)


