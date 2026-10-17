# TTC ablation (A0-A5, matched false-alarm rate)

Offline research only — not a real-vehicle safety system.

## Research question
At matched FA/10 min, does scale-TTC (E4) improve crash avoidance versus distance threshold (A1), time-headway (A2), and no system (A0)?

## Protocol
Pre-registered in 	tc_proof_protocol_v1.json. Decision rule and statistics locked before test open.

## Code
Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/ — rules, replay, analytic counterfactual, FA, stats, runner.

## Evidence status (2026-10-17)

| Claim | Status | Notes |
|---|---|---|
| C1 TTC accuracy | Weak (synthetic) / pending real | Common-frame AbsRel + binary TTC on synthetic_v1; needs capture_fcw_v2 |
| C2 Timeliness | Pending | Needs pass-1 GT + runtime |
| C3 Crash reduction | Locked A4 numbers only | REAR_le50 18/22, highway 23/34, PED 0/14 from crash_summary_v2 |
| C4 TTC-specific | Speculative | Matched-FA pipeline implemented; real FA-dev/test not on this machine |

## Repro gate (score assets)
- highway ALL 23/34: PASS
- REAR_le50 18/22: PASS
- FA CARLA 6 false onsets: PASS
- Runtime replay of A4: SKIPPED_MISSING_RUNTIME

## Synthetic dry-run
Pipeline smoke / unit tests only. Does **not** accept/reject the decision rule.

## CARLA pass-2
DEFERRED — see rtifacts/ttc_proof_v1/carla_pass2/DEFERRED.json.

## CCD
Pilot under D:/adas_rtx4060/ttc_proof/ccd. External validity for C2/C3 only.

## Data needed
Upload to G:/My Drive/ADAS/results/crash_v2_20261016/ then re-run offline phases.
