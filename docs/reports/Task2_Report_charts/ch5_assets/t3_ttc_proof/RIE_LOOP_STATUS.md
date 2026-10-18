# RIE_LOOP_STATUS (v2 continuous)

UTC: 2026-10-18T11:30:02.357622+00:00
Stop rule: close ALL gaps or HARD_BLOCK — **MET**

| Gap | Status | Notes |
|---|---|---|
| G-PED | HARD_BLOCKED | A11/A12/A13 all negative; offline rules exhausted |
| G-A73 | **CLOSED** | F2/F3 FAR-precision; FALSE/10min=3.001; FAR_prec=0.857 |
| G-LAT | HARD_BLOCKED | no admin clock lock |
| G-WX | HARD_BLOCKED | no rain/fog labels |

## OVERALL
**ALL_GAPS_RESOLVED_OR_BLOCKED**

## Gates
- pytest test_ttc_proof.py: 11 passed (A11-A13 in rules)
- A73 established: {'false_le_70pct_baseline': True, 'far_precision_ge_070': True, 'true_hazard_zero': True, 'established': True}

## PR
https://github.com/quanntm1206/FA26AI71-vision-adas/compare/object/machines-light-medium-heavy-20261003...exp/ttc-proof?expand=1
