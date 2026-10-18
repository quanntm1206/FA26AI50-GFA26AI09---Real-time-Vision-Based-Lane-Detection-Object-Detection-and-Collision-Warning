# RIE_LOOP_STATUS

Start/close UTC: 2026-10-18T11:16:21.193294+00:00  
Branch: `exp/ttc-proof` @ `D:\wt_ttc_proof`  
Stop rule: 1 Established claim OR hard-block — **MET (1 Established)**

| Track | Status | Notes |
|---|---|---|
| C Latency clocks | HARD_BLOCKED | no admin clock lock; `latency_blocked_rie.json` |
| A A8 postmortem | DONE | hurt=5 help=1 |
| A A10 holdout | NEGATIVE | A10=0.286 vs A4=0.571; not established |
| B A73 filter | **ESTABLISHED** | F1 D=4; FALSE/10min 1.000 (<=70% of 7.33); TH=0 |
| Closeout | DONE | CLAIMS_MAP updated |

## OVERALL
**RIE COMPLETE — 1 Established claim (A73 post-filter).** Ped A10 negative; latency hard-blocked.

## Gates
- pytest `test_ttc_proof.py`: 11 passed (A10 in ARMS)
- A10 established_criteria: {'rate_ge_A4': False, 'mcnemar_help_p05': False, 'silent_gain_ge_2': False, 'established': False}
- A73 established_criteria: {'false_le_70pct_baseline': True, 'true_hazard_zero': True, 'established': True}

## PR
- gh_auth may be False; compare:
  https://github.com/quanntm1206/FA26AI71-vision-adas/compare/object/machines-light-medium-heavy-20261003...exp/ttc-proof?expand=1
