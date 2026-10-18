# MERGE_REVIEW_NOTE (Heavy48 / exp/ttc-proof)

Updated: 2026-10-18T11:06:28.950943+00:00

## Intent
PR draft from `exp/ttc-proof` into `object/machines-light-medium-heavy-20261003` for review of TTC-proof Heavy48 artifacts + exploratory A8/A9 rules.

## Do NOT merge from this PR
- `object/machine-1-light-yolov10s`
- `object/machine-2-medium-yolo11s`
- `object/machine-3-heavy-yolov8s`

## Touch risk
| Area | Risk | Notes |
|---|---|---|
| `machine/exp/ttc_proof/rules.py` | Medium | Adds A8/A9 person-cue arms; A0-A5 locked paths unchanged |
| `gates/tests/test_ttc_proof.py` | Low | Asserts A8/A9 in ARMS |
| `docs/.../t3_ttc_proof/**` | Low | Status + heavy48 JSON |
| protocol/contracts | None | Not edited |

## Claims hygiene
- Matched-FA rerun: C3/C4 hold; RERUN_DELTA zero; no A4 retune
- FA remeasure: 2.045/10min
- Latency: **FINAL** (supersedes NOT_FINAL; hygiene v10)
- A8 holdout negative vs A4; no post-holdout retune
- A73 single-pass only; 2nd annotator out of scope

## Review checklist
- [ ] No protocol/contracts diffs
- [ ] A4 thr still 3.5
- [x] Latency FINAL stamped (v10); historical NOT_FINAL not promoted as current
- [ ] Machine branches not targeted


## RIE loop append (2026-10-18T11:16:21.193294+00:00)
- **Established claim:** A73 post-filter F1(D<=4) FALSE/10min 7.335 → 1.000 (single-labeller post-hoc).
- Ped A10: negative holdout (same pattern as A8); no retune.
- Latency Track C: CLOSED_FINAL after admin unlock.
- Still **do not** merge machine-1/2/3 from this PR.


## RIE v2 continuous (2026-10-18T11:30:02.357622+00:00)
- Gaps: G-PED negative ceiling Established + A22 deploy; G-A73 CLOSED; G-LAT CLOSED_FINAL; G-WX HARD_BLOCKED.
- Still do **not** merge machine-1/2/3 from this PR.


