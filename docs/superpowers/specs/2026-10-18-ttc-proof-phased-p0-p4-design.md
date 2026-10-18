# Design: Phased ttc-proof RIE (P0-P4)

Date: 2026-10-18T14:08:32Z
Branch: `exp/ttc-proof`
Worktree: `D:\\wt_ttc_proof`

## Intent
Close the "all tracks" request as a **phased** program: ship code/artifacts for P0-P2; SPEC-only for P3-P4. Never claim SoftRain/Fog tested without FCW frames; never silent reaction deploy retune; no protocol/contracts edits; no machine merges.

## Locked deploy
**A22** at `reaction_s=1.2`, `brake=1.0` unless A23 passes the same sandwich gates as A22.

## Phase outcomes
| Phase | Deliverable | Result |
|---|---|---|
| P0 | UTF-8 pack polish, section 4.11, a22_stats_harden, stretch_dry_run, push | Done (commit 8bea9eb+) |
| P1 | reaction_sensitivity_disclosure_v1 + PROTOCOL_NOTE | Done; deploy_reaction_s=1.2 |
| P2 | A23 risk-lag + thr_size neighborhood; ARMS pytest | ESTABLISHED_NEGATIVE_KEEP_A22 |
| P3 | SoftRain/Fog FCW capture SPEC + DATA_REQUEST | SPEC only; claim Deferred |
| P4 | Ped-earlier det/re-infer SPEC + DATA_REQUEST | SPEC only; no train |

## Decision rule (A23)
Deployable only if ped14 rate >= A22, hurt_vs_A22=0, hwy/FA identity to A4/A22. Else Established negative + keep A22.

## Explicit non-goals
- SoftRain tested claim without FCW `frames.jsonl`
- Changing locked deploy `reaction_s` from 1.2
- Editing `protocol/*.json` or `contracts/*`
- Actual CARLA capture or GPU training in this execution

## Validation
- P0: pack verify + stats JSON + stretch dry-run + push
- P1: disclosure JSON + deploy lock
- P2: pytest ARMS + sandwich/negative stamp
- P3/P4: spec files exist; no Established SoftRain; no train logs
