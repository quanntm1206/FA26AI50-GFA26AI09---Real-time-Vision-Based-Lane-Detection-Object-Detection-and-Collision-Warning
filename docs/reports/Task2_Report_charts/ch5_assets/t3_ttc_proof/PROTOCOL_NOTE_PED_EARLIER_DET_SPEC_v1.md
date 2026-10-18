# PROTOCOL_NOTE — ped-earlier detector / re-infer SPEC v1

Updated: 2026-10-18
Status: **SPEC ONLY** — no train in this phase.

## Goal
Move first person detection earlier on ep006/014/015 so CF-avoid is possible at locked reaction_s=1.2.

## Success metric
- first_person_det_t_s <= earliest_gt_ttc_warn_cf_ok.t_s (from `ped_cf_fail_hardblock_proof.json`)
- CF avoid true at reaction=1.2, brake=1.0 on those three episodes
- No highway/FA regression vs A22 sandwich gates

## Data prerequisite
RGB at:
`.../pass2/crash_test_ped_v1_p2_sys_b1.0/frames/<episode>/*.jpg`

## Future approve gates (not this phase)
1. Re-infer existing yolov10s at lower conf / alternate imgsz
2. If still lag: train plan (model, imgsz, data mix, seed=17) — separate approval + GPU budget

## Do not claim
- Offline FCW rules alone can open these eps (Established negative)
