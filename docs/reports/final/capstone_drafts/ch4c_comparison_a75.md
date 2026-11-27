## 4.5 Comparison with open-source systems (RQ3)

Under one protocol, OURS has the highest count of valid-threat onsets (97; the difference from LYNE, SDI and VCA_A is not measurable, and all counts use the owner's threat flag) of the ten systems compared but has the second-highest observed false-onset rate (eight of the nine other rows are lower, and six differences meet the unadjusted paired-bootstrap rule). In an ablation of one factor, changing the lead-selection rule lowers false warnings on the phone path; detector, tracker and range stay confounded. This section gives the design, then the evidence on three datasets, then the ablation.

### 4.5.1 Why and how the systems are compared

The earlier sections measure OURS against its own gates. A reader can still ask how it compares with free projects that solve the same task. The protocol therefore runs the other systems on the same frames, with the same calibration and the same scorer, and reports every system, also where OURS is worse. The nine other rows are OURS_PC (the PC replay of OURS with a fixed corridor lead), five tier B systems, and three tier A systems. Of these, OP (openpilot v0.11.2) and FP (flowpilot) use their own driving model; VCA (Vehicle-CV-ADAS), LYNE (Lyne-ADAS), SDI (self-driving-ish) and OADAS (open-adas) are detector-based projects. LYNE also ran on the phone (LYNE_PHONE), beside the phone runs of OURS and NAIVE. Licences, commits and model hashes are in Appendix C (Table C.5.1) [src: app_fps_protocol_v1.json#amendment_75.systems].

Row names carry their tier: no suffix means tier B (our rule on the system's detections and range), the suffix _A means tier A (the system's own rule), OURS_PC is our PC replay and the prefix PHONE_ marks a live phone run. Tier A evaluates each project-specific warning rule in our replay setup; the VCA, Lyne and open-adas rules are reimplementations, OADAS uses our detector, and the results do not establish what a user of the original project would experience. Tier B feeds the detections and ranges of the project into our rule (corridor of 1.75 m, nearest lead, on40 gate, ekf_h TTC, levels at 2.7 s and 1.5 s; for OP and FP the TTC is range divided by closing speed). It standardises much of the warning logic but does not isolate perception and range completely. SDI has no warning rule, so it has only tier B; OADAS has only tier A. Every system sees the same frames at its native rate and our calibration, and none of the other systems is tuned on these segments. OURS is not in the same position: its S12 margin was selected by leave-one-segment-out on the same 11 segments and other choices were checked on them, which favours OURS; its detector and lane student were also fine-tuned on frames of this A73 drive (fold-wise, Section 3.3; the report gives no crosswalk to the 11 warning-evaluation segments), and the other systems were not. OP and FP were developed on comma-fleet data (comma2k19 is of that kind; its use in their training is not verified), LYNE on Indian roads, VCA and SDI on COCO.

The claims rule is fixed in advance. "X more false than Y" is written only when the paired segment bootstrap 95 % interval (10,000 resamples, seed 75) excludes 0 under both the pessimistic and the optimistic counting of unlabelled onsets; a bound within 1.5 of 0 is called borderline (a descriptive label added in writing, not part of the registered rule; the registered label for such a pair is the one in the table). Where no paired bootstrap was run (comma2k19, CARLA) the text describes the numbers and states only where exact Poisson intervals do not overlap, which is a description and not a claim [src: app_fps_protocol_v1.json#amendment_75.claims_rule].

Labels. New onsets of all systems are clustered at 1 s and labelled on a page that shows no system name, in an order shuffled with seed 75, with the valid / invalid definition of the IVBSS field test [IVBSS2011]. A "valid threat" is a valid onset where a threat developed; "neutral" is valid with no threat developed and contributes to neither the false-onset count nor the strict-PPV numerator, but remains in the strict-PPV denominator of all labelled onsets. The owner labelled clusters 1 to 500. A second person labelled clusters 501 to 984, and the owner reviewed that half; the review is the primary label. The owner's review concurs with the second labeller on the label (99.6 %, Cohen's kappa 0.990; review concordance, not independent agreement) but not on threat developed (kappa 0.070: the owner marks 71 clusters as threat developed, the second labeller 3), so every metric that uses the threat flag depends on who labels. Two batches were added later: b3, the 37 onsets of the Lyne phone run, and b4, the 26 new clusters of the ablation. A nuisance flag marks warnings on far, non-closing leads; nuisance per hour and strict PPV (valid threat over all labelled onsets) are secondary and cannot turn a primary verdict. 983 of 984 clusters are labelled [src: docs/reports/final_RP_data/a75_labels/agreement_75f.json#agreement_owner_review_vs_labeller2_0501_0984].

Addendum 75h. Each onset takes the nearest label within 1 s over all label files, so adding b3 changed seven other systems (by at most 0.4 false warnings per hour) and moved the interval of OURS minus OURS_PC from 0.6 to 16.3 to 0.0 to 16.1. The matching rule was not changed after this was seen; the set with all labels is primary and the earlier sets are sensitivity rows (Table C.5.7). The addendum was registered after the numbers had been seen, and it removes one claim (OURS against OURS_PC).

### 4.5.2 comma2k19: radar-label results

On comma2k19, OP and FP have the lowest radar-false rates; OURS_PC sits with the other tier B detectors, and tier A VCA is far higher. An onset is a rising edge of the lead level (level 1 is caution or above, level 2 is imminent). It is radar-true if the radar TTC (distance over closing speed) is at most 4.0 s within the window from 0.5 s before to 1.5 s after the onset. A hard-brake event is warned if an onset falls from 3.0 s before to 0.5 s after it; there are four events. The data comprise 188 nominal one-minute highway segments at 20 fps; Table 4.5.1 uses a reported scored exposure of 3.12 h per system, and the per-segment scored durations are not given; the camera model uses the openpilot EON intrinsics with pitch assumed zero, so lateral errors are approximate. The label asks only whether a radar lead closing within 4 s existed, not whether a driver would have wanted the warning [src: scripts/ext75/c2k_score.py#docstring].

Table 4.5.1. How often does each system warn without a radar threat on comma2k19, at level 1 and at level 2? False per hour with exact Poisson 95 % interval; exposure 3.12 h for every system.

| System | Tier | L1 onsets | L1 false per hour (95 % CI) | L1 PPV | L1 hard brakes warned | L2 onsets | L2 false per hour (95 % CI) | L2 PPV | L2 hard brakes warned |
|---|---|---|---|---|---|---|---|---|---|
| OP | B | 14 | 0.0 (0.0 to 1.18) | 1.0 | 2/4 | 1 | 0.0 (0.0 to 1.18) | 1.0 | 1/4 |
| FP | B | 13 | 0.96 (0.2 to 2.81) | 0.769 | 2/4 | 2 | 0.32 (0.01 to 1.79) | 0.5 | 1/4 |
| OURS_PC | B | 31 | 4.49 (2.45 to 7.53) | 0.548 | 2/4 | 9 | 1.92 (0.71 to 4.19) | 0.333 | 1/4 |
| LYNE | B | 46 | 6.73 (4.17 to 10.29) | 0.543 | 2/4 | 11 | 2.56 (1.11 to 5.05) | 0.273 | 1/4 |
| VCA | B | 49 | 5.13 (2.93 to 8.33) | 0.673 | 2/4 | 7 | 1.28 (0.35 to 3.28) | 0.429 | 1/4 |
| SDI | B | 99 | 19.23 (14.68 to 24.76) | 0.394 | 2/4 | 23 | 3.85 (1.99 to 6.72) | 0.478 | 2/4 |
| LYNE_A | A | 19 | 3.85 (1.99 to 6.72) | 0.368 | 2/4 | 2 | 0.32 (0.01 to 1.79) | 0.5 | 0/4 |
| VCA_A | A | 376 | 115.71 (104.08 to 128.29) | 0.04 | 1/4 | 125 | 36.22 (29.85 to 43.55) | 0.096 | 0/4 |
| OADAS_A | A | 24 | 6.73 (4.17 to 10.29) | 0.125 | 0/4 | 24 | 6.73 (4.17 to 10.29) | 0.125 | 0/4 |

Source: [src: docs/reports/final_RP_data/a75_scores/OURS_PC_c2k_score.json#level1] and the other `*_c2k_score.json` files of the same folder (keys `level1`, `level2`).

![Figure 4.5.1. False onsets per hour on comma2k19: which systems warn without a radar threat, with 95 % intervals?](charts/fig_c2k.png)

Source: `charts/data_c2k.csv`.

No system warned on more than two of the four hard-brake events at level 1; with four events the column cannot separate the systems. Among tier B, the intervals of OURS_PC, LYNE and VCA overlap at level 1. SDI is higher and its interval does not overlap that of OURS_PC. OP is lower and its interval does not overlap that of OURS_PC; the interval of FP does. OP and FP rest on 14 and 13 onsets and were developed on comma-fleet data of this kind (Section 4.5.6). OADAS_A has equal level 1 and level 2 rows because it has one level. VCA_A warns on 361 radar-false onsets because its range uses an uncalibrated focal length; its median range error is 25.88 m (Table C.5.3). With our rule on its detections (VCA, tier B) the rate falls to a value close to OURS_PC. Most of the VCA_A false warnings therefore come from its range and rule and not from its detector; this is a reading of two rows, not a tested attribution.

### 4.5.3 A73 owner-label comparison

On the A73 labels, OURS has the second most false warnings per hour of ten rows and the highest count of valid-threat onsets. This is an onset count: one threat can give several onsets, so the 97 of OURS can exceed the 87 valid-threat onsets of Section 4.3, which were counted under addendum 58 and on a different label set. The 11 evaluation segments last 2.98 h in total. Paired point estimates in Table 4.5.3 are means over the segments both systems cover and need not equal the difference of the rates in Table 4.5.2, because exposure differs (for example 2.63 h for OADAS_A and 2.69 h for FP). Eight of the nine other rows have a lower observed rate than OURS; six of the nine pairwise differences meet the unadjusted claims rule. the exposure of each system is the part of that time its run covered. For every system every onset lies in a labelled cluster, so the pessimistic (unlabelled counted invalid), optimistic (unlabelled counted neutral) and estimate columns are equal, with two exceptions: one onset of VCA_A and four onsets of PHONE_OURS are unlabelled. Four counts of the shipped system appear in this report and are not compared with each other. S0 and S12 in Section 4.3 use the registered counting of addendum 58 (26.21 and 24.20 false onsets per hour; 87 valid threats). OURS here uses the gap-filled counting of addendum 75a with all labels and the PC mirror (80 invalid onsets, 26.9 per hour; 97 valid-threat onsets). PHONE_OURS is the live phone on 6 segments (28.9 per hour, estimate). Across these four records the displayed rates differ by 0.69 to 4.70 false onsets per hour, amounts comparable to the offline S12 effect of 2.0 per hour, but these records also differ in labels, replay procedure or system configuration, so the comparison does not isolate the counting convention. The phone rows form a separate block on 6 segments (1.6 h); the Lyne phone onsets were all labelled in batch b3, so LYNE_PHONE has no unlabelled onset [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

Table 4.5.2. How many false warnings per hour does each system produce on the A73 drive, and how many valid threats does it catch? False level >= 1 per hour on owner-reviewed labels including batch b3. "Valid-threat onsets" counts onsets labelled valid with threat developed (an onset count; 87 valid-threat onsets were counted for S0 under the rule of addendum 58). Strict PPV = valid threat divided by all labelled onsets. The phone block has no Poisson interval in the source.

| System | Pessimistic | Optimistic | Estimate | Poisson 95 % (pessimistic) | Valid-threat onsets | Nuisance per hour | Strict PPV |
|---|---|---|---|---|---|---|---|
| OURS (shipped) | 26.9 | 26.9 | 26.9 | 21.3 to 33.5 | 97 | 0.0 | 0.51 |
| OURS_PC (tier B) | 19.1 | 19.1 | 19.1 | 14.5 to 24.8 | 40 | 2.0 | 0.35 |
| OP (tier B) | 1.1 | 1.1 | 1.1 | 0.2 to 3.3 | 16 | 0.0 | 0.80 |
| FP (tier B) | 4.1 | 4.1 | 4.1 | 2.0 to 7.3 | 25 | 2.2 | 0.52 |
| LYNE (tier B) | 17.2 | 17.2 | 17.2 | 12.8 to 22.6 | 78 | 10.1 | 0.44 |
| VCA (tier B) | 18.4 | 18.4 | 18.4 | 13.8 to 24.1 | 54 | 9.2 | 0.37 |
| SDI (tier B) | 17.2 | 17.2 | 17.2 | 12.8 to 22.6 | 79 | 23.2 | 0.36 |
| LYNE_A (tier A) | 22.3 | 22.3 | 22.3 | 17.2 to 28.5 | 35 | 3.4 | 0.30 |
| VCA_A (tier A) | 9.5 | 9.1 | 9.2 | 6.3 to 13.8 | 73 | 86.8 | 0.19 |
| OADAS_A (tier A) | 39.5 | 39.5 | 39.5 | 32.3 to 47.9 | 28 | 23.6 | 0.13 |
| Phone runs, 6 segments | | | | | | | |
| PHONE_OURS | 30.0 | 27.5 | 28.9 | not reported | 69 | 1.4 | 0.56 |
| PHONE_NAIVE | 14.7 | 14.7 | 14.7 | not reported | 63 | 17.8 | 0.48 |
| LYNE_PHONE | 21.4 | 21.4 | 21.4 | not reported | 30 | 15.3 | 0.33 |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

Among the ten rows on the 11 segments, only OADAS_A (39.5 per hour) has more false warnings than OURS (26.9, Poisson 95 % 21.3 to 33.5). The other tier B systems sit at 17.2 to 19.1 per hour; OP and FP at 1.1 and 4.1. OURS also has the most valid-threat onsets (97, against 16 for OP and 25 for FP). The low false rate of OP and FP goes with few warnings overall, so the false-rate column must be read with the valid-caught column. VCA_A has a low false rate (9.5 per hour, pessimistic) but a nuisance rate of 86.8 per hour and a strict PPV of 0.19: it warns often on far leads that do not close. On the phone, LYNE_PHONE has 21.4 false warnings per hour, 30 valid-threat onsets and a nuisance rate of 15.3 per hour; PHONE_OURS has 28.9 and 69, PHONE_NAIVE 14.7 and 63.

![Figure 4.5.2. False level-1 warnings per hour against valid-threat onsets for the ten system rows on the 11 A73 test segments (reviewed labels including batch b3); each point is one row of Table 4.5.2.](charts/fig_a75_scatter.png)

Source: Table 4.5.2.

Table 4.5.3. Does OURS differ measurably from each other system? Paired segment bootstrap, OURS minus system b (10,000 resamples, seed 75). The claim holds only when the interval excludes 0 under both countings.

| System b | Segments | OURS minus b, pessimistic (95 % CI) | CI optimistic | Claim on false level >= 1 per hour | Valid-threat onsets, OURS minus b (95 % CI) |
|---|---|---|---|---|---|
| OURS_PC | 11 | 7.7 (0.0 to 16.1) | 0.0 to 16.1 | no measurable difference | 57 (23 to 101) |
| OP | 11 | 25.9 (15.9 to 38.0) | 15.9 to 38.0 | OURS more false | 81 (31 to 147) |
| FP | 11 | 23.2 (12.4 to 35.8) | 12.4 to 35.8 | OURS more false | 72 (26 to 131) |
| LYNE | 11 | 9.7 (2.0 to 18.2) | 2.0 to 18.2 | OURS more false | 19 (-16 to 61) |
| VCA | 11 | 8.7 (0.4 to 18.2) | 0.4 to 18.2 | OURS more false (borderline) | 43 (9 to 88) |
| SDI | 11 | 9.7 (2.2 to 18.5) | 2.2 to 18.5 | OURS more false | 18 (-18 to 63) |
| LYNE_A | 11 | 5.0 (-3.9 to 14.2) | -3.9 to 14.2 | no measurable difference | 62 (21 to 122) |
| VCA_A | 11 | 17.8 (8.8 to 30.1) | 8.8 to 30.9 | OURS more false | 24 (-28 to 93) |
| OADAS_A | 11 | -8.1 (-26.9 to 12.3) | -26.9 to 12.3 | no measurable difference | 69 (18 to 139) |
| PHONE_NAIVE | 6 | 12.9 (1.2 to 24.8) | 1.2 to 24.8 | OURS more false (borderline) | 15 (-19 to 53) |
| PHONE_OURS | 6 | -2.4 (-14.4 to 7.5) | -7.1 to 8.0 | no measurable difference | 9 (1 to 17) |
| LYNE_PHONE | 6 | 6.1 (-5.2 to 16.8) | -5.2 to 16.8 | no measurable difference | 48 (6 to 103) |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#paired_OURS_minus].

OURS has more false warnings than OP, FP, LYNE, VCA, SDI and VCA_A, which is six of the nine other rows, and more than PHONE_NAIVE on 6 segments. There is no measurable difference from OURS_PC, LYNE_A, OADAS_A, PHONE_OURS and LYNE_PHONE. The lower bounds against VCA (0.4) and PHONE_NAIVE (1.2) are close to 0, so those two claims are borderline. Across the 12 pairs, with two countings and two warning levels, no correction for multiplicity is applied, so no correction was computed, and claims with lower bounds near 0 (LYNE 2.0, SDI 2.2, VCA 0.4, PHONE_NAIVE 1.2 per hour) may not survive one. The PHONE_NAIVE row compares the OURS replay with the naive phone run on the same 6 segments (12.9 per hour); the registered phone-against-phone pair of amendment 74 (PHONE_OURS 30.0 against PHONE_NAIVE 14.7, difference 15.3, CI 4.06 to 29.46) is a different pair; its interval is for the pessimistic counting, and the optimistic paired interval is not reported, so that contrast cannot be checked against the two-counting rule. The claim against OURS_PC depends on the label set: with the reviewed labels without batch b3 the interval was 0.6 to 16.3 and the claim was "OURS more false"; with b3 it is 0.0 to 16.1 and the claim is not made. On the audible false rate, OURS has more false warnings than SDI, OP, FP, LYNE_A and LYNE_PHONE, fewer than OADAS_A, and no measurable difference in the other pairs. The valid-threat difference excludes 0 in favour of OURS against OURS_PC, OP, FP, VCA, LYNE_A, OADAS_A, PHONE_OURS (9, CI 1 to 17) and LYNE_PHONE (48, CI 6 to 103), and not against LYNE, SDI, VCA_A and PHONE_NAIVE. These results come from one drive day, one phone and about three hours.

### 4.5.4 The lead-rule ablation

Why OURS (26.9) and OURS_PC (19.1) differ. Both rows use the same warning rules (ekf_h TTC, on40 gate, levels at 2.7 s and 1.5 s, the S12 gate) on the same 11 segments, but through two perception paths. OURS is the shipped pipeline replayed through the PC mirror of the app on the logs of the phone runs (the live phone runs of Section 4.5.3 are the separate PHONE_OURS rows): the phone D-d detector (LiteRT, 544x960, fp16), the student lane model, and the lead selected inside the ego-lane polygon with the geo_hold rule. OURS_PC feeds the PC weights of the same D-d detector (960 px, confidence 0.25, NMS 0.7) into ByteTrack, the v2m range and a lead chosen as the nearest object whose ground point lies in a fixed 1.75 m corridor, with no lane model [src: scripts/ext75/run_tierb.py#docstring]. The detector inference configuration (input size, precision, runtime), the tracker and the lead selection differ between the two paths, and the comparison does not isolate any of them. OURS_PC makes 113 labelled onsets against 191 for OURS (invalid 57 against 80, valid threat 40 against 97, neutral 16 against 14). The observed audible false-onset rates are 10.4 per hour for OURS and 11.4 for OURS_PC; neither the audible contrast nor the primary level >= 1 contrast meets the claims rule. The corridor path has 57 fewer valid-threat onsets; this is a count difference, not a recall estimate, and the paired difference of 7.7 false per hour is not measurable (CI 0.0 to 16.1).

The ablation changes the lead selection and nothing else, in both directions, with existing code and without changing any parameter. V1 takes the phone logs of OURS, replayed through the PC mirror of the app (same detector, tracker and range) and re-selects the lead with the corridor rule. V2 takes the PC runs of OURS_PC (same detector, ByteTrack and range) and re-selects the lead with geo_hold and the ego-lane polygon, on the phone lane results of the same segment. A variant that swaps the detector and keeps the corridor was not run, because the phone logs only tracker output and not raw detections; detector, tracker and range therefore stay confounded. Two controls were run: the corridor adapter reproduces the lead flag of OURS_PC on all but 7 of 580,107 rows (rounding of the csv files), and the scorer reproduces the earlier scores of OURS and OURS_PC. The 26 new clusters of V1 and V2 were labelled before the score; with batch b3 no onset of the ablation is unlabelled, and its OURS row equals the OURS row of Table 4.5.2 [src: app_fps_protocol_v1.json#amendment_76.variants].

Table 4.5.4. Which factor changes false warnings and valid threats in the ablation? The caught-threat counts of the third column (53 for V1, 58 for V2) are not the strict-PPV numerators, which are the scorer's valid-threat onsets (57 and 60); the two counts are not interchangeable, and neither is a count of independently identified threat events. 11 segments, same warning rule, same reviewed labels, no unlabelled onset; false level 1 (L1) per hour pessimistic / optimistic / estimate. Paired claim: paired segment bootstrap of the row against its lead-rule counterpart (amendment 76), 95 % CI of false L1 per hour (both countings equal) and valid-threat difference.

| Row | Onsets | Caught-threat count | False L1 per hour, pess. | opt. | est. | False audible per hour, est. | Strict PPV | Paired claim |
|---|---|---|---|---|---|---|---|---|
| OURS (shipped; PC mirror of the app on the phone logs; geo_hold lead) | 191 | 97 | 26.9 | 26.9 | 26.9 | 10.4 | 0.51 | reference |
| V1: OURS on the phone logs, lead = 1.75 m corridor | 129 | 53 | 17.5 | 17.5 | 17.5 | 8.4 | 0.44 | OURS - V1: 3.0 to 17.4, OURS more false; valid 44 (15 to 80) |
| OURS_PC (PC runs, corridor lead) | 113 | 40 | 19.1 | 19.1 | 19.1 | 11.4 | 0.35 | OURS - OURS_PC: 0.0 to 16.1, no measurable difference; valid 57 (23 to 101) |
| V2: OURS_PC runs, lead = geo_hold + lane polygon | 147 | 58 | 22.2 | 22.2 | 22.2 | 11.4 | 0.41 | OURS_PC - V2: -9.9 to 3.4, no measurable difference; valid -18 (-37 to -4) |

Source: [src: docs/reports/final_RP_data/a76_scores/score_a76b.json#paired].

![Figure 4.5.3. Lead-rule ablation on the 11 A73 test segments: false level-1 warnings per hour and valid-threat onsets of OURS, V1 (OURS logs with the corridor lead), OURS_PC and V2 (OURS_PC runs with the geo_hold lead); values in Table 4.5.4.](charts/fig_a76_2x2.png)

Source: Table 4.5.4.

The reading is descriptive, as registered.

Changing the lead rule has a measurable effect on the phone path. With only the lead rule changed, OURS goes from 191 to 129 onsets and from 26.9 to 17.5 false warnings per hour (OURS - V1 is 9.4, CI 3.0 to 17.4), more than the whole OURS - OURS_PC gap. V1 is then not measurably different from OURS_PC (V1 - OURS_PC: -1.7, CI -7.6 to 2.7). This agrees with the root cause of Section 4.3: oncoming or adjacent vehicles swallowed by the ego-lane polygon. The price is valid-threat onsets: the reported caught-threat count of V1 is 53 against 97 for OURS (difference 44, CI 15 to 80; V1 has 57 scorer-labelled valid-threat onsets for the strict PPV, to which this interval does not apply). On the phone replay, replacing geo_hold and the lane-polygon selector with the fixed corridor reduced both the false-warning rate and the count of valid-threat onsets; the swap does not separate the polygon from the hold. On the PC path the change is smaller. Putting geo_hold and the lane polygon on the PC runs moves false warnings from 19.1 to 22.2 per hour (not measurable, -3.0, CI -9.9 to 3.4) and valid threats from 40 to 58 (-18, CI -37 to -4). Detector, tracker and range were varied together, so their separate effects are unknown. With geo_hold, OURS has more false warnings than V2 (4.7 per hour, CI 0.3 to 9.4, borderline); with the corridor, V1 and OURS_PC do not differ, and V1 has 13 more valid-threat onsets (CI 4 to 24). The lead rule adds 9.4 per hour on the phone path (CI 3.0 to 17.4) and 3.0 on the PC path (CI -3.4 to 9.9, not measurable); no paired interval was reported for the difference between the two within-path lead-rule effects, so a path-by-lead-rule interaction is not established, and the audible false rate does not differ measurably in any of the five pairs. V1 and V2 are diagnostic rows, not products; the app keeps geo_hold.

### 4.5.5 CARLA and runtime

On CARLA no system passes the NHTSA test set, and OURS reaches neither warning goal in any imminent episode. Eight systems have a run (OP and FP have none). The 38 collision episodes are the families LBRAKE, REVEAL and CUTIN; the pedestrian family has 92 episodes. "Warned" is the share of episodes with a warning before the impact; the median lead counts an episode without a warning as 0 s; G2 is the share with level 1 at least 2.0 s before impact and G1 the share with an audible warning at least 1.2 s before impact.

Table 4.5.5. Which systems warn early enough in CARLA collisions? 38 imminent episodes; NHTSA overall is the result on the NHTSA test set (LVS, LVM, LVD).

| System | Level 1 warned | Median lead L1 (s) | Audible warned | G2 | G1 | Pedestrian level 1 warned | NHTSA overall |
|---|---|---|---|---|---|---|---|
| OURS | 0.58 | 0.9 | 0.53 | 0.00 | 0.00 | 0.00 | FAIL |
| OURS_PC | 0.58 | 0.9 | 0.53 | 0.00 | 0.00 | 0.00 | FAIL |
| LYNE | 0.71 | 1.0 | 0.47 | 0.00 | 0.08 | 0.00 | FAIL |
| VCA | 0.61 | 0.9 | 0.53 | 0.08 | 0.03 | 0.00 | FAIL |
| SDI | 0.63 | 1.1 | 0.45 | 0.05 | 0.05 | 0.00 | FAIL |
| VCA_A | 0.61 | 0.2 | 0.61 | 0.00 | 0.00 | 0.58 | FAIL |
| LYNE_A | 0.55 | 0.1 | 0.50 | 0.00 | 0.00 | 0.00 | FAIL |
| OADAS_A | 0.92 | 0.8 | 0.92 | 0.08 | 0.34 | 0.41 | FAIL |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

G2 and G1 are reached in at most 8 % of the imminent episodes by every system except OADAS_A, whose G1 is 0.34. The rows of OURS and OURS_PC are identical. Only VCA_A (0.58) and OADAS_A (0.41) warn on the pedestrian family. No paired bootstrap was run on CARLA, so no pair is called better or worse.

Runtime. Chapter 5 reports the phone runtime of OURS, NAIVE and LYNE_PHONE; their accuracy on the same segments is Table 4.5.2. The other projects have no phone pipeline, so only model latency exists (Appendix C, Tables C.5.5 and C.5.6): on the PC GPU every detector and both driving models take 3.7 to 7.4 ms at p50, so single-model runtime does not separate the systems on that hardware.

### 4.5.6 Limits

Labels. The owner is the final decider and the earlier A73 labels are single-annotator. Agreement on the threat flag is low (kappa 0.070, Section 3.4); the onsets of OURS were mostly labelled in earlier sessions that were not blind to the system (only 17 clusters of its onsets are new in the blind pages), which can bias the OURS row (direction and size not measured), so valid-threat onsets, PPV, strict PPV and nuisance depend on the labeller. Cluster x75_0060 has no label. One drive day. All A73 results come from one day (2026-10-04), one phone, one camera mount and about three hours; the phone block has only 6 segments. Label matching. A new label can replace the nearest label of an onset of another system, and claims whose bound lies near 0 (OURS against OURS_PC, VCA, PHONE_NAIVE) depend on the label set and are read as borderline. Ports and commit age. The tier A rules of VCA and Lyne and the open-adas rule are re-implementations from source reading, and the open-adas run uses our detector; a port can differ from the original in ways that were not checked. The Lyne-ADAS commit was made one day before the comparison, so its defaults may change. VCA, SDI and open-adas were not run as phone pipelines, so no claim about their phone behaviour is made. Home advantage and small radar sample. OP and FP were developed on comma-fleet data and are run here on comma2k19, and in the recordings openpilot was engaged; whether its own forward collision warning is suppressed in that state was not verified [src: app_fps_protocol_v1.json#amendment_39d.openpilot_reference]. Their rows rest on 14 and 13 level 1 onsets, and only four hard-brake events exist. Confounded ablation. Detector, tracker and range stay together because the detector-swap variant could not be run; the estimated lead-rule effects are 9.4 and 3.0 false onsets per hour on the phone-log and PC paths but their difference was not tested, so no single share is assigned to any factor. Tier A on comma2k19 and KITTI uses a camera model that the original projects were not built for, so the VCA_A and OADAS_A rows mostly show that their range formulas do not fit the calibration, not that their ideas are wrong.

Among the ten configured rows of the 11-segment comparison, OURS had the highest observed owner-labelled valid-threat onset count (97) and the second-highest observed false-onset rate (26.9 per hour). Eight of the nine other rows had lower point estimates, and six differences met the unadjusted paired-bootstrap rule (OP, FP, LYNE, VCA, SDI and VCA_A). The primary label set did not support a false-rate difference from OURS_PC (an earlier label set did), and the VCA and six-segment PHONE_NAIVE contrasts are borderline. These comparisons are exploratory: no multiplicity adjustment was applied, most OURS onsets were labelled in non-blind sessions, and the rows are tested configurations, not the original products. Ablation: changing only the lead rule on the phone logs lowers false warnings from 26.9 to 17.5 per hour (difference 9.4, CI 3.0 to 17.4) and the reported caught-threat count from 97 to 53 (difference 44, CI 15 to 80). The lead rule is the one factor varied; detector, tracker and range are confounded, so no claim is made that other factors have no effect. Scope: on comma2k19 and CARLA the comparison is descriptive (no system passes the NHTSA set, and OURS reaches neither warning goal in any imminent episode); all A73 results come from one drive day and labels whose threat flag depends on the labeller.
