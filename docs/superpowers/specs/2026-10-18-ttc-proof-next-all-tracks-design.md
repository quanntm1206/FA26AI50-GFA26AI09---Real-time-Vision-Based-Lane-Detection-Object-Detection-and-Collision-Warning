# Design: Next RIE all-tracks (ped then SoftRain)

Date: 2026-10-18T14:27:12Z
Branch: exp/ttc-proof

## Intent
Execute sequenced all-tracks: ped RGB → reinfer → train-if-needed → A22 sandwich → SoftRain met-eval. Deploy lock A22 @ reaction_s=1.2.

## Outcome this execution
| Track | Result |
|---|---|
| T0 | BLOCKED_AWAITING_DROP (ped frames/ + SoftRain FCW absent) |
| T1 | BLOCKED_NO_RGB |
| T2 | BLOCKED_NO_RGB_EVAL (refuse unevaluable train); PROTOCOL_NOTE_PED_TRAIN_v1 |
| T3 | KEEP_A22 |
| T4 | Deferred / BLOCKED_NO_FCW_FRAMES |

overall: DATA_GATED_KEEP_A22

## Non-claims
- SoftRain Established without FCW frames
- Ped train Established-negative without a completed sandwich run
- Reaction deploy retune from 1.2

## Resume
Drop data per DATA_REQUEST_* then: python docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_next_all_tracks_gates.py
