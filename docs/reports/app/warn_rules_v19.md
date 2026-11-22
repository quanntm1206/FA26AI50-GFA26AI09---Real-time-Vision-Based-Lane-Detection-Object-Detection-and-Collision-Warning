# Amendment 19: warning rules for false FCW (P_vru3, U1). NO-GO

Registered in `app_fps_protocol_v1.json` amendment_19 (commit 35e63ff) before any number. Base = the interactive default after G1:
S0 with range v2m, ttc ekf_h, ttc_gate on40.

## Question
On phone KITTI the default gives 1.637 false warnings per minute (14 onsets), recall 0.709 and 2/10 missed events. The owner KPI is
<= 1.0 per minute. Can a warning rule that changes ONE thing lower this without losing recall?

## Research behind the candidates (ml-cpv-research, 2026-11-22)
- **Vault, `2026-10-16-fcw-gates-negative`:** range / lead-age gates bought fewer false warnings only by losing early warnings.
  Persistence for every class (P_all3) was therefore not registered.
- **ISO 15623:2013:** TTC under constant relative speed; the system should warn without nuisance or false alerts.
- **CAMP FCW, NHTSA DOT 34015:** warning thresholds on inverse TTC, the same quantity as the EKF-h state r = 1/TTC.
- **Kılıçarslan & Zheng, T-ITS 2019:** monocular expansion TTC needs filtering of its noise.
- **Byrne & Taylor, ICRA 2009 (vault note):** the uncertainty of expansion-based TTC can be computed.
- **Euro NCAP AEB/LSS VRU v4.4:** FCW before TTC 1.7 s; the app warns at 2.7 s.

These sources are listed in `Phân chia/Integration_Triet_Khang/REFERENCES.md` §3d.

## Candidates (one change each vs the default)
- **P_vru3:** a VRU level (pedestrian / rider / bicycle / motorcycle) counts only from the 3rd consecutive row with level >= 1 of that
  track. It works on the logged level, so it is exact. This is amendment 17's V1, scored now against the correct base.
- **U1 (confident warning):** the EKF-h hysteresis is fed r − 1.0·σ_r instead of r. σ_r = sqrt(P11) of ScaleEkf, and z = 1.0 was
  fixed beforehand.

## Mirror (amendment 17's limitation is fixed)
`scripts/phone/warn_rules_replay.py` (tests in `tests/phone/test_warn_rules_replay.py`, 8 passed) replays TtcEkfH, TtcHysteresis,
the closing gate, pruning and the lead on40 stage gate, as in TtcFilters.kt / TracksCsv.kt. Parameters come from
`assets/depth_ttc_v1.json`.

Checked on G1def_ (16 clips, 42,038 rows; `D:/FA26AI71_pipe/as_runs/v19/mirror_check.json`):
- level agreement 1.000, lead level agreement 1.000;
- |Δttc| p50 9.7e-7 s and p99 3.5e-5 s;
- ttc present in both or absent in both: 1.000.

The scored base gives exactly the app's numbers (1.637 / 0.709 / 2). The mirror is valid, so U1 is scored.

## Result (`kitti_replay_score.py`, runs G1def_; `D:/FA26AI71_d4/out/amend19/v19_offline.json`)

| variant | FCW P | FCW R | F1 | false /min | missed | first-warning delay p90 s | false-warning causes (`fw_<v>.json`) |
|---|---|---|---|---|---|---|---|
| base (mirror) | 0.510 | 0.709 | 0.593 | 1.637 | 2 / 10 | 0.13 | 6 no_gt, 4 ttc_near_thr, 3 ttc_far, 1 out_corridor |
| P_vru3 | 0.528 | 0.691 | 0.598 | 1.520 | 2 / 10 | 0.13 | 6 no_gt, 2 ttc_near_thr, 3 ttc_far, 2 out_corridor |
| U1 | 0.518 | 0.400 | 0.451 | **0.701** | 5 / 10 | 0.44 | 4 no_gt, 0 ttc_near_thr, 1 ttc_far, 1 out_corridor |

Gate: false <= 1.0 /min or a drop >= 25 %; recall >= 0.70; missed not above 2; amendment 12c.
- **P_vru3: FAIL on two gates.** False warnings drop only 7 % (1.520). Recall is 0.691 < 0.70; it would be within 5 % on its own, but
  12c needs exactly one failed gate.
- **U1: FAIL.** The false-warning gate passes (0.701), but recall is 0.400 and 5/10 events are missed.

**No candidate passes: no Kotlin port, no phone run, the app is unchanged.**

## What we learned
- **The mechanism is confirmed.** U1 removes all 4 ttc_near_thr onsets and 2 of the 3 ttc_far onsets, which are the noisy-TTC
  warnings. With z = 1 the lower bound is too strict: σ_r is large for the first ~1 s of a track, so true warnings come late
  (p90 0.13 → 0.44 s) or never.
- **A smaller z or a time-varying z might pass, but must not be tuned on these 16 clips.** Select it on the KITTI sequences not yet
  used (0004, 0009, 0013, 0018, 0019; they need phone replay runs), then confirm on the 16.
- **Audit of the 6 no_gt onsets** (Claude looked at the KITTI frames with the phone box and every label drawn). None is a detector
  hallucination:
  - 3 (seq 0007, frames 383 / 391 / 399): real cars occluded in the queue ahead, removed by the GT filter or inside a DontCare region.
  - 1 (0001 / 212): a parked car behind the fence, off the path, in a DontCare region. The lead selection is wrong.
  - 2 (0016 / 141, 157): the app box covers only the bicycle or only the rider, so its IoU with the KITTI Cyclist box is below 0.5.

  These are 0.70 /min of the 1.637: occlusion / DontCare handling in the scorer, the lead corridor, and a VRU class split. Changing
  the scorer would move the gate, so this is not done. A lead-corridor or rider+bicycle box merge rule would be a new amendment,
  chosen on the unused sequences.
- **The KPI <= 1.0 /min is not reached by any single rule tested so far** (amendments 15, 17, 19).
