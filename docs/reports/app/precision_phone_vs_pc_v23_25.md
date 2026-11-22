# Why does the phone lose precision to the PC pipeline? Amendments 23 (H3), 24 (H1), 25 (H2)

Owner request 2026-11-22: research why the phone FCW has worse false warnings / precision than the PC pipeline, PC first if
needed. Each step was registered in `app_fps_protocol_v1.json` before its numbers:
- amendments 23 and 24: commit 3962d13;
- amendment 25: commit 97fdae0.

## Starting point (8 KITTI sequences 0000–0008 without 0004)
PC = D1 960 + ByteTrack + dtt EKF-h + GeoCorridor (`D:/FA26AI71_d4/out/amend6/pc_kitti`). Phone = default S0 (G1def_).

| | phone (on40) | PC (no on40) | PC + on40 (H3) |
|---|---|---|---|
| false warnings /min | 1.326 | 2.211 | **1.326** |
| TP / FP warned frames | 60 / 45 | 72 / 38 | 72 / 26 |
| precision / recall | 0.571 / 0.723 | 0.655 / 0.867 | **0.735 / 0.867** |
| missed events | 2 / 8 | 0 / 8 | 0 / 8 |

Sources: `D:/FA26AI71_d4/out/amend23/{phone8,pc_on40}.json`, `fw_pc_on40.json`.

**H3 (descriptive):**
- With the same on40 gate, the phone and the PC have the same number of false onsets.
- The PC warns on more correct frames, warns for fewer wrong frames and misses nothing.
- Per sequence, the whole gap is seq 0007 (a slow queue with occluded cars):

  | | TP | FP frames | missed |
  |---|---|---|---|
  | phone | 35 | 38 | 2 |
  | PC | 47 | 15 | 0 |

- On 0007 the two leads agree on only 65 % of the common frames.
- At frame 383 the same lead (IoU 0.83) is level 2 on the phone and 0 on the PC.

## H1 (amendment 24): box-height jitter → EKF sigma_e. REJECTED by the stop rule
Box-height residual against a 7-frame local line, MAD:

| run | MAD (px) |
|---|---|
| phone dev 0004 / 0009 / 0013 | 1.092 |
| phone 0000–0008 | 0.801 |
| PC 0000–0008 | 0.462 |

- The phone boxes jitter about 1.7× more than the PC boxes, but stay below the filter's sigma_e of 1.5 px.
- The registered stop rule (sigma_e_phone <= 1.5 px → reject without replay) applies.
- Tails, descriptive only: |r| > 5 px in 7.2 % / 5.9 % / 4.4 % of rows.

## H2 (amendment 25): lead = geo_hold (GeoCorridor + LeadHold, already in the app)
Phone KITTI on battery: 16 clips + 3 dev clips, variant V2 = v2m / ekf_h / geo_hold + ttc_gate on40.

| set | lead | TP / predicted | P | R | F1 | false /min | missed | TTC MAE |
|---|---|---|---|---|---|---|---|---|
| 16 clips | app (default) | 78 / 153 | 0.510 | 0.709 | 0.593 | 1.637 | 2 / 10 | 0.628 |
| 16 clips | **geo_hold** | 91 / 156 | **0.583** | **0.827** | **0.684** | 1.637 | **1 / 10** | 0.628 |
| dev | app | 22 / 63 | 0.349 | 0.647 | 0.454 | 2.471 | 1 / 7 | 0.518 |
| dev | **geo_hold** | 26 / 60 | 0.433 | 0.765 | 0.553 | 2.471 | 1 / 7 | 0.518 |

- Bootstrap over sequences (2000 resamples, seed 17), ΔF1 vs base: 16 clips [0.000, +0.151]; dev [0.000, +0.378].
- Sources: `D:/FA26AI71_d4/out/amend25/h2_16v4.json`, `h2_devv4.json`.

**Gate of amendment 25** (false <= 1.0 /min or a drop >= 25 %; recall >= 0.70; missed <= 2; 12c):
- False warnings: 1.637, unchanged. FAIL, and 12c does not apply.
- Recall 0.827: pass. Missed 1 <= 2: pass. Dev direction agrees.
- **Verdict under the registered gate: FAIL**, because only the false-warning count was gated.

**But geo_hold closes most of the precision / recall gap to the PC:**
- Recall +0.118, precision +0.073, one fewer missed event.
- False onsets and TTC MAE are unchanged.
- It helps on dev too.
- The ΔF1 CI touches 0, so the evidence is moderate.
- This is the same direction as app_test_protocol_v2 (dev F1 0.682 vs 0.585, eval CI crossing 0).

## Conclusions
1. **The phone's extra false warnings vs the PC come from the missing gate on the PC, not from the phone.** With on40 on both
   sides, false onsets are equal (1.326 /min on 8 sequences).
2. **The precision / recall gap comes from lead selection** (seq 0007). The app's own geo_hold lead recovers most of it on the
   phone: recall 0.709 → 0.827.
3. **Box jitter is real but is not the cause** (H1 rejected).
4. **The KPI <= 1.0 false /min is still not met by any change.** The remaining false onsets are the same for PC and phone:
   occluded / DontCare cars, near-threshold TTC, a rider / bicycle box split.

## Owner decision
geo_hold improves recall and precision but fails the registered false-warning gate. Options:
- (a) Make it the default through a new amendment whose gate is F1 / recall with false not higher; this needs an A73 ABBA and
  a video, and the phone must be charged.
- (b) Keep it as a measured option only.
