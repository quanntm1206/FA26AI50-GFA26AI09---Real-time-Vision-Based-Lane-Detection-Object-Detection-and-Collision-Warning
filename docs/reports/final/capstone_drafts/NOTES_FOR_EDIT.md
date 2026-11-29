# Notes for later editing (owner decisions that may change)

## 1. Names of the distance and TTC rungs (decision 2026-11-26)
The body uses the names of the 17/11 report: distance B1, B2 (DisNet), V2, V2-M, FUc, L1, L2 (research); TTC LS-5, EKF-h (`ekf_h` in code), T3. The owner asked for a note so this can be changed later.

| 17/11 report name (used in the body) | Code name on branch `depth/dev-math-model-20261121` | What it is |
|---|---|---|
| B1 | D0 | textbook class heights, Z = f H / h |
| B2 (DisNet) | (reference script `12b_disnet_reference.py`) | 3x100 MLP on inverse box height, width, diagonal and class means |
| V2 | (per-class effective height) | H_eff = median(Z h / f) on the training day |
| V2-M | D1 | heights fitted to the nearest face Z_near (reference-point correction) |
| FUc | D2 | V2-M size cue fused with a road-plane (ground) cue in log space |
| (D5, not in the body ladder) | D5 | Kalman filter on ln Z; FAIL on two gates on the phone |
| L1, L2 (research) | L1, L2 | residual head on FUc; camera-invariant head on the width rung |
| two-frame ratio (reference) | T0 | TTC from the box-height ratio of two frames |
| LS-5 | T1 | least-squares fit of ln h over 5 frames |
| EKF-h | T2 | extended Kalman filter on [ln scale, r = 1/TTC], hysteresis |
| T3 (research) | T3 | EKF-h plus a KLT scale cue inside the box |

Name clash to watch: "B1" also names a KITTI split and an ABBA arm elsewhere; the body writes "rung B1" for the distance rung. To switch to the branch names, replace the first column by the second in Table 3.5 and Table 4.2.4 and update Appendix D.

## 2. Where the numbers of the ladder come from
`docs/reports/app/range_ttc_v13.md` (PC replay on 21 KITTI Tracking sequences, L15-L20; phone replay on 16 clips, L28-L30; D5 phone L83-L90), `docs/reports/app/ttc_t3_v15.md` (T3), protocol amendments 13-16, and the branch `origin/depth/dev-math-model-20261121` (`results/v12/compare.md`: AbsRel on KITTI Object validation and nuScenes, TTC MiD on nuScenes; `results/v12/locked_results.json`). Rungs without a number in these files are left empty in the table, not estimated.

## 3. Points that need the owner
- Confirm the KITTI sequence set of the 17/11 integrated-pipeline evaluation (18 in the 17/11 report; 21 minus 0018 and 0019 is 19).
- Confirm each A73 image used in the report after the automatic blur (plates and faces) before it is committed.
- The Drive clips are referenced by path in Appendix E; no video is embedded.
