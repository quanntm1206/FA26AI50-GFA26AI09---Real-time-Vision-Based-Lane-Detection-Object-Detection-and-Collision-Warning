# Comparison with open-source ADAS projects (amendment 75)

This section compares the shipped pipeline (OURS) with open-source driver-assistance projects and with the openpilot family. It follows protocol amendment 75 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75] its addenda 75a to 75h and the ablation of amendment 76. Everything in this section was registered before the numbers it reports. Where a number is not yet produced, a placeholder is shown and the producing script is named.

Three things are reported here and kept apart. First, what the protocol says (the method). Second, the numbers that exist today: comma2k19 radar-label scoring, KITTI replay, and the phone run of Lyne-ADAS. Third, the numbers of the final score, computed with the owner-reviewed labels: the A73 comparison, the CARLA comparison, the one-factor ablation of amendment 76 and the model latency. Nothing of the chapter is pending: the Lyne phone labels and the commit hashes are in.

## 1. Why this comparison, and the rule for claims

The earlier chapters measure OURS against its own gates. A reader can still ask how a system like this compares with free projects that solve the same task. Amendment 75 answers that with the same frames, the same calibration and the same scorer for every system, and it reports every system, also where OURS is worse [src: app_fps_protocol_v1.json#amendment_75.fairness] [src: app_fps_protocol_v1.json#amendment_75.claims_rule].

The claims rule is fixed in advance. "X better than Y" is allowed only when the paired segment (or episode) bootstrap 95 % interval, with 10,000 resamples and seed 75, excludes 0 [src: app_fps_protocol_v1.json#amendment_75.claims_rule]. No paired bootstrap has been run for the comma2k19, KITTI and CARLA numbers below. So Sections 4 and 5.2 do not write "better" or "worse" for any pair of systems. They describe the numbers and state where the exact Poisson 95 % intervals do not overlap, which is a descriptive statement and not a claim. For the A73 owner labels the paired bootstrap exists (Section 5.1), and a pair is described as "more false" only where the rule above is met [src: docs/reports/final_RP_data/a75_scores/score_reviewed.json#paired_OURS_minus].

## 2. Systems compared

| System | What it is | Licence | Commit or version | Where it ran here |
|---|---|---|---|---|
| OURS | Shipped pipeline: D-d detector, v2m range, ekf_h TTC, on40 gate, geo_hold lead, S12 gate; lane student UFLDv2 distilled from CLRNet-R18 [src: app_fps_protocol_v1.json#amendment_75.systems.OURS] | project code | branch `app/exp-test-20261110` [src: C:/a75_sbs/README.md#last line]; amendment 75 was registered at commit e64e2753 of this branch (2026-11-26); the S12 gate of the app is commit 26e9ae7 [src: docs/handoff/HANDOFF_2026-11-25_session-8a9cfe99.md#L54-L56]; the phone runs replayed as OURS record no app commit or version; every run logs the same detector model hash d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f (variant 544x960_fp16_dd) and the same lane model hash 71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301, which identify the models but not the app code [src: docs/reports/final_RP_data/source_hashes.json#ours_app_build] | PC replay (OURS_PC) and the Samsung A73 phone (amendment 74) |
| OP | openpilot v0.11.2 supercombo model (comma.ai) [src: app_fps_protocol_v1.json#amendment_75.systems.OP] | MIT [OpenPilot] | 6939d172e85e3b91f16d90cc8de72e8f938cc196 (tag v0.11.2, dated 2026-10-14); the HEAD of the clone used equals the commit of the tag on GitHub [src: docs/reports/final_RP_data/source_hashes.json#openpilot] [OpenPilot] | PC only; on-device numbers stay those of amendment 58c [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.other_projects_on_phone] |
| FP | flowpilot f2 supercombo [src: app_fps_protocol_v1.json#amendment_75.systems.FP] | GPL-3.0 [FlowPilot] | 59f5cf3ff0fb5ca7b483b146f3bf4fee30239410, dated 2024-05-17 [src: docs/reports/final_RP_data/source_hashes.json#flowpilot] | PC only |
| VCA | Vehicle-CV-ADAS: YOLO COCO detector and its own forward collision warning [src: app_fps_protocol_v1.json#amendment_75.systems.VCA] | GPL-3.0 [src: app_fps_protocol_v1.json#amendment_75.systems.VCA] | d292461aba91b4b3a8fef9231c76f45ede82165a, dated 2024-10-02 [src: F:/ext75/COMMITS.txt#L1] | PC (tier A and B); phone: model latency only |
| LYNE | Lyne-ADAS: Python port of its Kotlin forward collision warning, with its YOLOv8n Indian-roads model [src: app_fps_protocol_v1.json#amendment_75.systems.LYNE] | MIT [src: app_fps_protocol_v1.json#amendment_75.systems.LYNE] | 09da6dc762e6364ada2c5d7a1a3458cee5bd9ad0, dated 2026-11-25 [src: F:/ext75/COMMITS.txt#L2] | PC (tier A as LYNE_A, tier B as LYNE); phone as LYNE_PHONE (addendum 75c) |
| OADAS | open-adas: its danger-zone warning, run on our detector because its own weights are not available [src: app_fps_protocol_v1.json#amendment_75.systems.OADAS] | MIT [src: app_fps_protocol_v1.json#amendment_75.systems.OADAS] [OpenADAS] | 4b739267d5da402730fcec697b4c8646f39f8ac1, dated 2023-10-24 [src: docs/reports/final_RP_data/source_hashes.json#open_adas] | PC, tier A only (OADAS_A) |
| SDI | self-driving-ish: YOLOX-nano and LapDepth; it has no warning rule of its own [src: app_fps_protocol_v1.json#amendment_75.systems.SDI] | Apache-2.0 [src: app_fps_protocol_v1.json#amendment_75.systems.SDI] | b9f72be7143a20212d33550bd23b54364019820b, dated 2022-02-12 [src: F:/ext75/COMMITS.txt#L3] | PC, tier B only; phone: model latency only |

Source: the rows cite their own files; third-party code and models are stored under `F:/ext75` and are not in git [src: app_fps_protocol_v1.json#amendment_75.storage].

Three points about the table. The Lyne-ADAS commit used is one day old at the time of the comparison, so the project is very young and its defaults may change. The open-adas port is not a run of the original weights; the original needs a calibration carpet and its CenterNet weights could not be downloaded, so the port uses our detector and a pinhole bird's-eye model from the dataset calibration (disclosed) [src: E:/wt_app_test/scripts/ext75/oadas_tiera.py#docstring]. OP and FP use their own supercombo model, whose training data include comma2k19, so they have a home advantage on that dataset (see Section 7).

## 3. Fairness design

### 3.1 Two tiers

Tier A (native) runs each system with its own models and its own warning rule at the repository defaults. Tier B (same rule) feeds each system's detections and ranges into our rule: corridor of 1.75 m, nearest lead, the on40 gate, ekf_h on its range (for OP and FP, TTC = x / closing), and levels at 2.7 s and 1.5 s. Tier B isolates the quality of perception and range from the quality of the warning logic [src: app_fps_protocol_v1.json#amendment_75.tiers]. Tier A tells what a user of that project would experience. Tier B tells whether the project's perception would be enough if it were given our warning logic.

Tier B detectors are the repository defaults: VCA uses Ultralytics yolov10n at 640 px, confidence 0.4, NMS 0.5; LYNE uses its YOLOv8n Indian-roads weights at 320 px, confidence 0.26 (0.40 times 0.65 from its Kotlin code), NMS 0.5; OURS_PC uses the D-d detector at 960 px [src: E:/wt_app_test/scripts/ext75/run_tierb.py#docstring]. SDI runs through the same path; it has no warning rule, so it has no tier A [src: app_fps_protocol_v1.json#amendment_75.systems.SDI].

The tier A rules were re-implemented from reading the source, with the file and line cited in the port. For VCA the warning is a median of the last five collision distances with a 1.5 m "WARNING" and a 3.0 m "PROMPT" threshold, and its distance comes from a pinhole formula with an uncalibrated focal length of 100 [src: E:/wt_app_test/scripts/ext75/vca_tiera.py#docstring]. For Lyne the Python port keeps its ground-plane range with a width prior, a looming least-squares TTC, and significance thresholds of 2 sigma (caution) and 3 sigma (brake) [src: app_fps_protocol_v1.json#amendment_75.systems.LYNE]. For open-adas a warning is reported as level 2 because it has one audible level [src: E:/wt_app_test/scripts/ext75/oadas_tiera.py#docstring].

### 3.2 Same frames, same calibration, no tuning

Every system sees the same frames at its native rate (OP and FP at 20 Hz, the others at 10 Hz). Calibration comes from our files (A73 calibration per segment, the CARLA camera, the KITTI calibration, comma2k19 native). No system is tuned on test data. Training data and home advantages are disclosed: Lyne trained on Indian roads, VCA and SDI on COCO, OP and FP on comma2k19 [src: app_fps_protocol_v1.json#amendment_75.fairness].

### 3.3 Datasets and metrics

| Dataset | Used for | Metrics (registered) |
|---|---|---|
| A73 drive, 11 evaluation segments | Real driving with owner labels | False level >= 1 per hour and false audible per hour (exact Poisson 95 %), valid threats caught out of 87, imminent warnings, PPV (Wilson) |
| CARLA, episodes of amendments 65 / 66b and 71 | Controlled collisions | Warning lead time, NHTSA pass per trial, range error by class |
| KITTI Tracking, 21 sequences (LiDAR) | Range and TTC accuracy | Range AbsRel and delta < 10 %, TTC MAE, FCW precision and recall, false warnings per minute |
| comma2k19, 188 segments (radar) | Radar-label check | Lead range error against radar, false onsets per hour by radar TTC, hard-brake recall out of 4 |
| Runtime | Cost | ms per frame on the same PC GPU and model size; phone numbers only where measured |

Source: [src: app_fps_protocol_v1.json#amendment_75.datasets_metrics]. The comma2k19 data are Chunk_1, 188 one-minute segments of California highway, 1164 x 874 at 20 fps; the camera model uses the EON intrinsics of openpilot v0.7.10 with pitch assumed zero, so lateral and corridor errors are approximate [src: app_fps_protocol_v1.json#amendment_39c.data] [src: app_fps_protocol_v1.json#amendment_39c.camera].

### 3.4 Blind owner labels and the label addenda

New warning onsets of all systems are clustered at 1 s and labelled by the owner on a page that shows no system name, with the order shuffled with seed 75. The labels follow the IVBSS definition of amendment 37 [IVBSS2011] and are used for amendment 75 only [src: app_fps_protocol_v1.json#amendment_75.datasets_metrics.A73] [src: E:/wt_app_test/scripts/ext75/label_blind.py#docstring]. Eight addenda were registered; the last one (75h) was registered after the numbers of 75g had been seen, and says so.

- Addendum 75a. The onset counter of the earlier code counts an onset only on a level change between two consecutive lead rows. A system that writes no row while it has no lead then misses an onset after a gap (open-adas, which writes rows only while warning, showed zero onsets). The fix fills a level-0 row at every frame without a row and is applied to all systems. OURS onsets can therefore differ from amendments 59 to 74; those earlier numbers are not changed [src: app_fps_protocol_v1.json#amendment_75.addendum_75a].
- Addendum 75b. After 75a the new onsets of all systems merge into 984 clusters (715 without VCA tier A), far more than the 100 to 300 expected. The owner labels a prefix of k clusters of the shuffled list, which is a simple random sample. For each system, unlabelled onsets inside labelled clusters are counted with their labels; the rest get the system's sample shares (ratio estimate). In the end the whole list was labelled, so k reached 983 of 984 (cluster x75_0060 has no label in either half) and the estimate equals the count for every system except those with unlabelled supplementary onsets (Section 5.1). Intervals combine a cluster bootstrap (2000, seed 75) with the segment bootstrap. At least k = 200 is needed before the A73 comparison is reported; below that only a pessimistic bound (unlabelled counted invalid) and an optimistic bound (unlabelled counted neutral) are reported [src: app_fps_protocol_v1.json#amendment_75.addendum_75b].
- Addendum 75c. Lyne-ADAS also runs on the phone (Section 4.4) [src: app_fps_protocol_v1.json#amendment_75.addendum_75c].
- Addendum 75d. The owner noticed many warnings on far, non-closing leads. Under the IVBSS rule these are "valid, no threat developed", which counts as neutral and enters neither false per hour nor PPV, so a system that warns often on far leads is not penalised. The label page therefore gets an optional "nuisance" flag. Two secondary metrics are added: nuisance per hour, and strict PPV (valid threat divided by all labelled onsets, including neutral). They are shown beside the primary metrics and cannot turn a primary verdict [src: app_fps_protocol_v1.json#amendment_75.addendum_75d].
- Addendum 75e. Clusters x75_0001 to x75_0500 were labelled by the owner and x75_0501 to x75_0984 by a second person. On the same random cluster order the share of threat = y among valid labels was 112 of 363 in the first part and 3 of 338 in the second, while the invalid share was similar (26 % and 30 %). The difference is attributed to the labellers, not to the data. The registered rule makes the owner's review of the second labeller's labels the primary label for 501 to 984, and asks for the agreement between the two and for the unreviewed results as a sensitivity row [src: app_fps_protocol_v1.json#amendment_75.addendum_75e].
- Addendum 75f. The review exists (484 clusters). The rule was registered before any reviewed number or agreement was computed. Agreement of the owner review with the second labeller on the 484 clusters: 99.6 % for the label (valid, invalid, unsure), Cohen's kappa 0.990. For valid-threat (valid and threat developed) the agreement is 86 %, kappa 0.070, because the owner marks 71 clusters as threat developed and the second labeller 3. For the nuisance flag among clusters both call valid without threat (269) the agreement is 97 %, kappa 0.900 [src: docs/reports/final_RP_data/a75_labels/agreement_75f.json#agreement_owner_review_vs_labeller2_0501_0984] [src: app_fps_protocol_v1.json#amendment_75.addendum_75f].
- Addendum 75g. The owner labelled batch b3, the 37 onsets of the Lyne phone run. It was registered before any score with b3 and assumed that only the Lyne phone rows and two unlabelled onsets of the ablation would change [src: app_fps_protocol_v1.json#amendment_75.addendum_75g].
- Addendum 75h. The check of 75g failed: seven other systems changed, because the matching rule gives each onset the nearest label within 1 s over all label files and some b3 labels are nearer to an onset of another system than its earlier label. The rule was not changed. The score with all labels is the primary result, the earlier scores are sensitivity rows, and a rule that matches an onset only to labels of its own system was considered and not adopted, since it would change the rule after the results were seen. The addendum was registered after the numbers had been seen, and it weakens one claim (OURS against OURS_PC) [src: app_fps_protocol_v1.json#amendment_75.addendum_75h].

## 4. Results available now

### 4.1 comma2k19, radar label

An onset is a rising edge of the lead level (level >= 1, and level 2 separately). An onset is radar-true if the radar TTC (distance divided by closing speed) is at most 4.0 s within the window from 0.5 s before to 1.5 s after the onset. False per hour is the count of radar-false onsets divided by the exposure, with an exact Poisson 95 % interval. A hard-brake event is warned if an onset falls in the window from 3.0 s before to 0.5 s after it; there are four such events [src: E:/wt_app_test/scripts/ext75/c2k_score.py#docstring]. The exposure is 3.12 h for every system [src: E:/week_runs/a75/OURS_PC_c2k_score.json#exposure_h].

This label is generated by radar, not by the owner, and it asks a narrower question than the A73 label. It asks whether a radar lead closing within 4 s existed. It does not ask whether the driver would have wanted the warning.

Table 1. Level 1 (caution or above), comma2k19, radar label.

| System | Tier | Onsets | Radar-false | False per hour (95 % CI) | PPV | Hard brakes warned | src |
|---|---|---|---|---|---|---|---|
| OP | B | 14 | 0 | 0.0 (0.0 to 1.18) | 1.0 | 2/4 | [src: E:/week_runs/a75/OP_c2k_score.json#level1] |
| FP | B | 13 | 3 | 0.96 (0.2 to 2.81) | 0.769 | 2/4 | [src: E:/week_runs/a75/FP_c2k_score.json#level1] |
| OURS_PC | B | 31 | 14 | 4.49 (2.45 to 7.53) | 0.548 | 2/4 | [src: E:/week_runs/a75/OURS_PC_c2k_score.json#level1] |
| LYNE | B | 46 | 21 | 6.73 (4.17 to 10.29) | 0.543 | 2/4 | [src: E:/week_runs/a75/LYNE_c2k_score.json#level1] |
| VCA | B | 49 | 16 | 5.13 (2.93 to 8.33) | 0.673 | 2/4 | [src: E:/week_runs/a75/VCA_c2k_score.json#level1] |
| SDI | B | 99 | 60 | 19.23 (14.68 to 24.76) | 0.394 | 2/4 | [src: E:/week_runs/a75/SDI_c2k_score.json#level1] |
| LYNE_A | A | 19 | 12 | 3.85 (1.99 to 6.72) | 0.368 | 2/4 | [src: E:/week_runs/a75/LYNE_A_c2k_score.json#level1] |
| VCA_A | A | 376 | 361 | 115.71 (104.08 to 128.29) | 0.04 | 1/4 | [src: E:/week_runs/a75/VCA_A_c2k_score.json#level1] |
| OADAS_A | A | 24 | 21 | 6.73 (4.17 to 10.29) | 0.125 | 0/4 | [src: E:/week_runs/a75/OADAS_A_c2k_score.json#level1] |

Table 2. Level 2 (imminent), comma2k19, radar label.

| System | Tier | Onsets | Radar-false | False per hour (95 % CI) | PPV | Hard brakes warned | src |
|---|---|---|---|---|---|---|---|
| OP | B | 1 | 0 | 0.0 (0.0 to 1.18) | 1.0 | 1/4 | [src: E:/week_runs/a75/OP_c2k_score.json#level2] |
| FP | B | 2 | 1 | 0.32 (0.01 to 1.79) | 0.5 | 1/4 | [src: E:/week_runs/a75/FP_c2k_score.json#level2] |
| OURS_PC | B | 9 | 6 | 1.92 (0.71 to 4.19) | 0.333 | 1/4 | [src: E:/week_runs/a75/OURS_PC_c2k_score.json#level2] |
| LYNE | B | 11 | 8 | 2.56 (1.11 to 5.05) | 0.273 | 1/4 | [src: E:/week_runs/a75/LYNE_c2k_score.json#level2] |
| VCA | B | 7 | 4 | 1.28 (0.35 to 3.28) | 0.429 | 1/4 | [src: E:/week_runs/a75/VCA_c2k_score.json#level2] |
| SDI | B | 23 | 12 | 3.85 (1.99 to 6.72) | 0.478 | 2/4 | [src: E:/week_runs/a75/SDI_c2k_score.json#level2] |
| LYNE_A | A | 2 | 1 | 0.32 (0.01 to 1.79) | 0.5 | 0/4 | [src: E:/week_runs/a75/LYNE_A_c2k_score.json#level2] |
| VCA_A | A | 125 | 113 | 36.22 (29.85 to 43.55) | 0.096 | 0/4 | [src: E:/week_runs/a75/VCA_A_c2k_score.json#level2] |
| OADAS_A | A | 24 | 21 | 6.73 (4.17 to 10.29) | 0.125 | 0/4 | [src: E:/week_runs/a75/OADAS_A_c2k_score.json#level2] |

The numbers are also in `charts/data_c2k.csv`, and Figure 1 (`charts/fig_c2k_false_per_h.png`) plots false per hour with the intervals.

How to read the two tables, without claims:

- No system warned on more than two of the four hard-brake events at level 1. The sample is four events, so the hard-brake column cannot separate the systems.
- Among the tier B systems, the intervals of OURS_PC, LYNE and VCA overlap at level 1. SDI is higher and its interval does not overlap with that of OURS_PC. OP shows the lowest value and its interval does not overlap with that of OURS_PC; the interval of FP does overlap with it. The OP and FP rows rest on 14 and 13 onsets, and these models were trained on this dataset (Section 7). This is descriptive. The registered paired bootstrap was not run here.
- In tier A, VCA_A warns on a very large number of radar-false onsets, because its range formula uses an uncalibrated focal length and its median range error is large (Table 3). OADAS_A has the same count at level 1 and level 2 by construction, since it has one level.
- Tier B moves VCA from the highest false rate to a value similar to OURS_PC (compare the VCA and VCA_A rows). Tier A and tier B for Lyne differ less. This says that most of the VCA_A false warnings come from its range and rule and not from its detector. It is a reading of two rows, not a tested attribution.

### 4.2 Lead range against radar

Table 3 shows, for the same runs, how far the lead range of each system is from the radar range. Lead rows are matched to the nearest radar sample within 0.1 s; only samples with radar status and distance between 10 and 60 m are used [src: E:/wt_app_test/scripts/ext75/c2k_score.py#docstring].

Table 3. Lead range against radar, comma2k19.

| System | Tier | Matched pairs | Median abs error (m) | Median relative error | Median signed error (m) | src |
|---|---|---|---|---|---|---|
| OP | B | 98173 | 1.97 | 0.059 | 1.81 | [src: E:/week_runs/a75/OP_c2k_score.json#lead_range_vs_radar] |
| FP | B | 98518 | 2.36 | 0.068 | 2.11 | [src: E:/week_runs/a75/FP_c2k_score.json#lead_range_vs_radar] |
| OURS_PC | B | 4524 | 1.25 | 0.085 | 0.87 | [src: E:/week_runs/a75/OURS_PC_c2k_score.json#lead_range_vs_radar] |
| LYNE | B | 3924 | 1.22 | 0.086 | 0.82 | [src: E:/week_runs/a75/LYNE_c2k_score.json#lead_range_vs_radar] |
| VCA | B | 4234 | 1.71 | 0.119 | 1.48 | [src: E:/week_runs/a75/VCA_c2k_score.json#lead_range_vs_radar] |
| SDI | B | 4936 | 2.84 | 0.234 | 1.09 | [src: E:/week_runs/a75/SDI_c2k_score.json#lead_range_vs_radar] |
| LYNE_A | A | 36688 | 3.77 | 0.106 | -1.44 | [src: E:/week_runs/a75/LYNE_A_c2k_score.json#lead_range_vs_radar] |
| VCA_A | A | 13991 | 25.88 | 0.897 | -25.88 | [src: E:/week_runs/a75/VCA_A_c2k_score.json#lead_range_vs_radar] |
| OADAS_A | A | 280 | 18.74 | 1.59 | 17.85 | [src: E:/week_runs/a75/OADAS_A_c2k_score.json#lead_range_vs_radar] |

The pair counts differ by more than an order of magnitude between systems. OP and FP write one lead row per frame at 20 Hz [src: E:/wt_app_test/scripts/ext75/op_tierb.py#docstring], while the other systems run at 10 Hz and write a lead row only while they have a lead. So the medians are not computed on the same set of moments. The VCA_A error is almost the whole distance, with a negative sign (range too short), which matches the uncalibrated focal length in its distance formula. OADAS_A has 280 pairs; its row is not a stable estimate.

### 4.3 KITTI tracking replay

The KITTI replay uses the 21 training sequences with LiDAR range as reference [src: app_fps_protocol_v1.json#amendment_75.datasets_metrics.KITTI]. The scorer is the same for all systems (`kitti_replay_score_v1`, match IoU 0.5, 10 fps, warning at 2.7 s, bootstrap over sequences with 2000 resamples and seed 17) [src: E:/week_runs/a75/OURS_PC/kitti_score.json#dtt_config]. The scorer's registered bootstrap was not used to compare systems here.

Table 4. KITTI replay, 21 sequences. "n" is the number of range matches. "n/a" means the scorer returned no value (no TTC pair was matched).

| System | Tier | Range n | AbsRel | delta < 10 % | TTC MAE (s) | FCW precision | FCW recall | False warnings per min | src |
|---|---|---|---|---|---|---|---|---|---|
| OURS_PC | B | 24868 | 0.0949 | 0.671 | 1.57 | 0.625 | 0.763 | 2.63 | [src: E:/week_runs/a75/OURS_PC/kitti_score.json#variants.metrics] |
| LYNE | B | 13377 | 0.1019 | 0.626 | 2.20 | 0.549 | 0.623 | 2.85 | [src: E:/week_runs/a75/LYNE/kitti_score.json#variants.metrics] |
| VCA | B | 17375 | 0.0981 | 0.638 | 1.92 | 0.774 | 0.742 | 1.20 | [src: E:/week_runs/a75/VCA/kitti_score.json#variants.metrics] |
| SDI | B | 20914 | 0.145 | 0.51 | 2.66 | 0.561 | 0.602 | 4.06 | [src: E:/week_runs/a75/SDI/kitti_score.json#variants.metrics] |
| LYNE_A | A | 782 | 0.1811 | 0.286 | n/a | 0.109 | 0.12 | 0.90 | [src: E:/week_runs/a75/LYNE_A/kitti_score.json#variants.metrics] |
| VCA_A | A | 2213 | 0.8671 | 0.0 | n/a | 0.039 | 0.689 | 5.41 | [src: E:/week_runs/a75/VCA_A/kitti_score.json#variants.metrics] |
| OADAS_A | A | 142 | 0.0404 | 0.993 | n/a | 0.014 | 1.0 | 0.15 | [src: E:/week_runs/a75/OADAS_A/kitti_score.json#variants.metrics] |

Notes on Table 4. The tier B rows use the same range and TTC code (`pc_prior`, `pc_ekf_h`), so differences between them come from the detector and the box quality. The tier A rows use each system's own range ("native"), and the number of range matches is far smaller. The OADAS_A AbsRel of 0.0404 rests on 142 matches and cannot be compared with the other rows; its precision of 0.014 shows that nearly all of its warnings are false. The number of FCW ground-truth positives also differs between systems because it counts only ground truth that the system's boxes matched [src: E:/week_runs/a75/LYNE_A/kitti_score.json#variants.metrics.fcw.gt_pos].

### 4.4 Phone runtime: Lyne-ADAS on the Galaxy A73 beside OURS

Addendum 75c ports the Lyne-ADAS L1 pipeline to the phone. It copies the Kotlin sources of fusion, inference, configuration, performance, calibration and logging byte for byte into a separate module, and replaces only the camera by a video frame source that decodes the A73 clip in real time. Lyne's own tier selector, detector provider, backend order, scheduler, thermal policy and fusion engine run unchanged. The user interface, CameraX, GPS, IMU and audio are not used [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.system] [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.harness]. Disclosed deviations: LiteRT 1.4.2 instead of 1.0.1; geometry fixed to the calibrated A73 values with height auto-calibration off; speed taken from the ego CSV; blocked-lens suppression off [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.deviations_disclosed]. The run used the six segments of amendment 74, one run each, battery only, with a fan, as in amendment 74 [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.runs].

Table 5. Phone runtime on the Galaxy A73. OURS and NAIVE are amendment 74 (six runs each); LYNE_PHONE is amendment 75c (six runs).

| System | FPS (mean) | FPS (lowest run) | Frame time p95 (ms) | Dropped share | Thermal minutes at status >= 2 (total) | Battery (% per hour) | src |
|---|---|---|---|---|---|---|---|
| OURS | 13.50 | 13.30 | 82.2 (total frame time, median of runs) | not recorded | 0.0 | 24.9 (mean) | [src: E:/week_runs/a74/runtime_74.json#OURS] |
| NAIVE | 13.51 | 13.28 | 81.7 (total frame time, median of runs) | not recorded | 0.0 | 25.4 (mean) | [src: E:/week_runs/a74/runtime_74.json#NAIVE] |
| LYNE_PHONE | 14.84 (mean of six runs; the source gives a median of 14.87) | 14.68 | 55.0 (Lyne's own frame latency, median of runs) | 0.5 (median) | 4.0 | 27.0 (median) | [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run] [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#median_over_runs] |

The values are in `charts/data_phone_runtime.csv`, and Figure 2 (`charts/fig_phone_runtime.png`) plots them. The LYNE_PHONE mean is the sum of the six per-run FPS values (14.9, 14.92, 14.88, 14.84, 14.68, 14.85) divided by six [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run.fps].

How to read Table 5. The frame times are not like for like. For OURS and NAIVE the value is the 95th percentile of the app's total frame time; for LYNE_PHONE it is Lyne's own fusion-frame latency. The two pipelines also do different work per frame. Lyne's phone path uses an int8 detector at an input size of 256 on NNAPI, with a median object stage of about 50 ms and a lane (drivable area) stage of about 137 ms [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run.object_ms_ema_median] [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run.lane_ms_ema_median] [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run.backend] [src: E:/week_runs/a75/LYNE_PHONE_runtime.json#per_run.input]; OURS runs the D-d detector at 544 x 960 on the GPU and the lane student on the HTP [src: app_fps_protocol_v1.json#amendment_74.arms.OURS]. Half of the frames offered to Lyne were dropped, because the scheduler was busy. So a higher FPS here does not mean a better pipeline. It shows that both can sustain roughly 13 to 15 processed frames per second on this phone, under a fan, with no thermal throttling in OURS and 4.0 thermal minutes in total for Lyne over six runs. No accuracy claim follows from this table. The accuracy comparison of the two on the same segments is the A73 owner-label table in Section 5.1.

## 5. Results of the final score

### 5.1 A73 owner-label comparison (addenda 75b, 75d, 75f)

The numbers come from `score_all.py` run on all owner labels: the owner's labels for clusters 1 to 500, the owner's review of the second labeller's labels for 501 to 984, and the supplementary batch b3 with the Lyne phone onsets [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#labels] [src: app_fps_protocol_v1.json#amendment_75.addendum_75f] [src: app_fps_protocol_v1.json#amendment_75.addendum_75g]. Addendum 75h registered this label set as the primary one. The reason is that the first run with b3 showed that a new label can replace the nearest label of an onset of another system: the matching rule of amendment 75 gives each onset the nearest label within 1 s over all label files, and it was not changed. The same numbers without b3 stay as a sensitivity row (Table 6d) [src: app_fps_protocol_v1.json#amendment_75.addendum_75h]. The minimum k = 200 of addendum 75b is met, because 983 of 984 clusters are labelled. For the systems run on all 11 evaluation segments (2.6 to 3.0 hours each), every onset is inside a labelled cluster, so the pessimistic, optimistic and estimate columns are equal; the only exception is VCA_A with one unlabelled onset. Producing script: `scripts/ext75/score_all.py`, which uses `compare_score.per_segment` and the paired segment bootstrap; the tables of this chapter are generated by `scripts/ext75/ch4c_tables.py` [src: scripts/ext75/score_all.py#docstring] [src: scripts/ext75/ch4c_tables.py#docstring].

Table 6. False level >= 1 per hour on the 11 A73 evaluation segments (owner-reviewed labels). "Valid threats caught" counts onsets labelled valid with threat developed. Strict PPV = valid threat divided by all labelled onsets (75d).

| System | Pessimistic | Optimistic | Estimate | Poisson 95 % (pessimistic) | Valid threats caught | Nuisance per hour (75d) | Strict PPV (75d) |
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

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

What the table says, in order of what matters most:

- OURS has the second most false warnings per hour of the ten rows: 26.9 per hour (Poisson 95 % 21.3 to 33.5). Only OADAS_A, which runs the open-adas rule with our detector, has more (39.5). The tier B systems of the other projects sit at 17.2 to 19.1 per hour, and openpilot and flowpilot at 1.1 and 4.1 [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems.OURS.a73] [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems.OP.a73].
- OURS also catches the most valid threats (97), against 16 for OP and 25 for FP. The low false rate of OP and FP goes together with few warnings overall, so Table 6 must be read with the valid-caught column and not on its own. A paired comparison of the valid threats caught is in Table 6c.
- VCA_A has a low false rate (9.5 per hour, pessimistic) but a nuisance rate of 86.8 per hour and a strict PPV of 0.19: it warns often on far leads that do not close. That is the case the nuisance flag of addendum 75d was added for.

Table 6b. The same metrics for the phone runs of amendment 74 and addendum 75c (6 segments, 1.6 hours). The Lyne phone onsets were labelled by the owner in batch b3, so its three columns are equal. PHONE_OURS still has 4 unlabelled onsets.

| System (6 segments) | Pessimistic | Optimistic | Estimate | Unlabelled onsets | Valid threats caught | Nuisance per hour (75d) | Strict PPV (75d) |
|---|---|---|---|---|---|---|---|
| PHONE_OURS (phone) | 30.0 | 27.5 | 28.9 | 4 | 69 | 1.4 | 0.56 |
| PHONE_NAIVE (phone) | 14.7 | 14.7 | 14.7 | 0 | 63 | 17.8 | 0.48 |
| LYNE_PHONE (phone) | 21.4 | 21.4 | 21.4 | 0 | 30 | 15.3 | 0.33 |

Table 6c. Paired segment bootstrap, OURS minus system b (10,000 resamples, seed 75). The claim column follows the rule of Section 1 and holds only when the interval excludes 0 under both countings (pessimistic and optimistic).

| System b | Segments | OURS minus b, pessimistic (95 % CI) | CI optimistic | CI estimate | Claim on false level >= 1 per hour | Valid threats caught, OURS minus b (95 % CI) |
|---|---|---|---|---|---|---|
| OURS_PC | 11 | 7.7 (0.0 to 16.1) | 0.0 to 16.1 | 0.0 to 15.9 | no measurable difference | 57 (23 to 101) |
| OP | 11 | 25.9 (15.9 to 38.0) | 15.9 to 38.0 | 15.4 to 38.2 | OURS more false | 81 (31 to 147) |
| FP | 11 | 23.2 (12.4 to 35.8) | 12.4 to 35.8 | 12.4 to 36.3 | OURS more false | 72 (26 to 131) |
| LYNE | 11 | 9.7 (2.0 to 18.2) | 2.0 to 18.2 | 1.8 to 18.2 | OURS more false | 19 (-16 to 61) |
| VCA | 11 | 8.7 (0.4 to 18.2) | 0.4 to 18.2 | 0.6 to 17.7 | OURS more false | 43 (9 to 88) |
| SDI | 11 | 9.7 (2.2 to 18.5) | 2.2 to 18.5 | 2.3 to 18.2 | OURS more false | 18 (-18 to 63) |
| LYNE_A | 11 | 5.0 (-3.9 to 14.2) | -3.9 to 14.2 | -3.3 to 14.9 | no measurable difference | 62 (21 to 122) |
| VCA_A | 11 | 17.8 (8.8 to 30.1) | 8.8 to 30.9 | 8.7 to 31.1 | OURS more false | 24 (-28 to 93) |
| OADAS_A | 11 | -8.1 (-26.9 to 12.3) | -26.9 to 12.3 | -27.8 to 11.4 | no measurable difference | 69 (18 to 139) |
| PHONE_NAIVE | 6 | 12.9 (1.2 to 24.8) | 1.2 to 24.8 | 1.4 to 24.0 | OURS more false | 15 (-19 to 53) |
| PHONE_OURS | 6 | -2.4 (-14.4 to 7.5) | -7.1 to 8.0 | -11.2 to 7.0 | no measurable difference | 9 (1 to 17) |
| LYNE_PHONE | 6 | 6.1 (-5.2 to 16.8) | -5.2 to 16.8 | -4.6 to 16.8 | no measurable difference | 48 (6 to 103) |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#paired_OURS_minus] [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#paired_OURS_minus_est].

The paired claims on false level >= 1 per hour are: OURS has more false warnings than OP, FP, LYNE, VCA, SDI and VCA_A on the 11 segments, and more than PHONE_NAIVE on 6 segments. There is no measurable difference from OURS_PC, LYNE_A, OADAS_A, PHONE_OURS and LYNE_PHONE. The lower bounds are close to 0 for VCA (0.4) and PHONE_NAIVE (1.2 pessimistic, 1.4 estimate), and the bound against OURS_PC is 0.0. That claim depends on the label set: with the reviewed labels without batch b3 the interval was 0.6 to 16.3 and the claim was "OURS more false"; with b3 it is 0.0 to 16.1 and the claim is not made, because some onsets of OURS receive a nearer label from b3 (addendum 75h). On the audible false rate, OURS has more false warnings than SDI, OP, FP, LYNE_A and LYNE_PHONE, fewer than OADAS_A, and no measurable difference in the other pairs [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#paired_OURS_minus]. The valid-threat difference excludes 0 in favour of OURS against OURS_PC, OP, FP, VCA, LYNE_A, OADAS_A, PHONE_OURS (9, CI 1 to 17) and LYNE_PHONE (48, CI 6 to 103), and not against LYNE, SDI, VCA_A and PHONE_NAIVE. These are results on one drive day, one phone and about three hours. OURS is worse than most of the other systems on false warnings per hour, and the chapter states it as it is.

Why OURS (26.9) and OURS_PC (19.1) differ. Both rows use the same warning rules (ekf_h TTC, on40 gate, levels 2.7 and 1.5 s, the S12 gate with m = 2) on the same 11 segments, but they are two different perception paths. OURS is the shipped pipeline replayed through the PC mirror of the app: the phone detector `yolo11n_e5_544x960_fp16_dd` (LiteRT, 544x960, fp16), the UFLD student lane model, and the lead selected inside the ego-lane polygon with the geo_hold rule. OURS_PC feeds the PC weights of the same D-d detector (`best.pt`, 960 px, confidence 0.25, NMS 0.7) into ByteTrack, the v2m range and a lead chosen as the nearest object whose ground point lies in a fixed 1.75 m corridor, with no lane model [src: app_fps_protocol_v1.json#amendment_75.systems.OURS] [src: scripts/ext75/run_tierb.py#docstring] [src: scripts/phone/pc_ttc_kitti.py#L9] [src: docs/handoff/HANDOFF_2026-11-25_session-8a9cfe99.md#L29-L35]. The detector weights, input size and precision, the tracker and the lead selection therefore all differ at once.

What the labelled counts show: OURS_PC makes 113 labelled onsets against 191 for OURS (invalid 57 against 80, valid threat 40 against 97, neutral 16 against 14). The gap is in the level 1 onsets: the audible false rate is 10.4 per hour for OURS and 11.4 per hour for OURS_PC, so at the audible level the two are the same [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems.OURS_PC.a73.secondary_75d]. The corridor path warns less, loses 57 valid threats and removes 23 invalid onsets, so it trades recall for fewer false warnings. The paired difference of false level 1 warnings between the two (7.7 per hour) is not measurable with the final labels (CI 0.0 to 16.1, Table 6c). Amendment 76 then tested one factor at a time (below).

Amendment 76 ablation. The earlier version of this section only interpreted the gap. Amendment 76 changes the lead selection and nothing else, in both directions, with the existing code and without changing any parameter [src: app_fps_protocol_v1.json#amendment_76.question] [src: app_fps_protocol_v1.json#amendment_76.variants]. V1 takes the phone runs of OURS (same detector, tracker and range) and re-selects the lead with the corridor rule of OURS_PC. V2 takes the PC runs of OURS_PC (same detector, ByteTrack and range) and re-selects the lead with the app's geo_hold and ego-lane polygon, on the phone lane results of the same segment. The variant that would swap the detector and keep the corridor (V3) was not run, because the phone logs only tracker output and not raw detections; the detector, the tracker and the range therefore stay confounded and are measured together [src: app_fps_protocol_v1.json#amendment_76.variants.V3_not_run]. Two controls were run: the corridor adapter reproduces the `is_lead` flag of OURS_PC on all but 7 of 580,107 rows (rounding of the csv files), and the scorer reproduces `score_reviewed.json` for OURS and OURS_PC [src: app_fps_protocol_v1.json#amendment_76.run.controls] [src: app_fps_protocol_v1.json#amendment_76.result.control_C2]. The owner labelled the 26 new clusters of V1 and V2 (batch b4) before the score. The first score left one onset of each variant unlabelled, on the Lyne batch b3; the b3 labels cover them, so the final ablation has no unlabelled onset, and its OURS row equals the OURS row of Table 6 [src: app_fps_protocol_v1.json#amendment_75.addendum_75h].

Table 6f. The ablation (11 segments, same warning rule, same reviewed labels).

| Row | Onsets | Unlabelled | Invalid (pessimistic) | Valid threats caught | False L1 per hour, pess. | opt. | est. | False audible per hour, est. | Strict PPV |
|---|---|---|---|---|---|---|---|---|---|
| OURS (shipped, phone runs, geo_hold lead) | 191 | 0 | 80 | 97 | 26.9 | 26.9 | 26.9 | 10.4 | 0.51 |
| V1: OURS phone runs, lead = 1.75 m corridor | 129 | 0 | 52 | 53 | 17.5 | 17.5 | 17.5 | 8.4 | 0.44 |
| OURS_PC (PC runs, corridor lead) | 113 | 0 | 57 | 40 | 19.1 | 19.1 | 19.1 | 11.4 | 0.35 |
| V2: OURS_PC runs, lead = geo_hold + lane polygon | 147 | 0 | 66 | 58 | 22.2 | 22.2 | 22.2 | 11.4 | 0.41 |

Source: [src: docs/reports/final_RP_data/a76_scores/score_a76b.json#systems].

Table 6g. Paired segment bootstrap of the ablation (10,000 resamples, seed 75). A pair is called "more false" only if both countings exclude 0.

| Pair (a - b) | 95 % CI of false L1 per hour, pessimistic | optimistic | Claim, false L1 per hour | Claim, false audible per hour | Valid threats caught, a - b (95 % CI) |
|---|---|---|---|---|---|
| OURS - V1 (lead rule changed on the phone runs) | 3.0 to 17.4 | 3.0 to 17.4 | OURS more false | no measurable difference | 44 (15 to 80) |
| OURS_PC - V2 (lead rule changed on the PC runs) | -9.9 to 3.4 | -9.9 to 3.4 | no measurable difference | no measurable difference | -18 (-37 to -4) |
| OURS - V2 (same lead rule, other perception) | 0.3 to 9.4 | 0.3 to 9.4 | OURS more false | no measurable difference | 39 (13 to 68) |
| V1 - OURS_PC (same lead rule, other perception) | -7.6 to 2.7 | -7.6 to 2.7 | no measurable difference | no measurable difference | 13 (4 to 24) |
| OURS - OURS_PC (everything differs) | 0.0 to 16.1 | 0.0 to 16.1 | no measurable difference | no measurable difference | 57 (23 to 101) |

Source: [src: docs/reports/final_RP_data/a76_scores/score_a76b.json#paired].

Reading, which is descriptive as registered [src: app_fps_protocol_v1.json#amendment_76.reading]:

- The lead rule is the factor with a measurable effect on the phone path. With only the lead rule changed, OURS goes from 191 to 129 onsets and from 26.9 to 17.5 false warnings per hour (OURS - V1 is 9.4, 95 % CI 3.0 to 17.4), which is larger than the whole OURS - OURS_PC gap (7.7, CI 0.0 to 16.1, not measurable). V1 is then not measurably different from OURS_PC on false warnings (V1 - OURS_PC: -1.7, CI -7.6 to 2.7). This agrees with the root cause found before amendment 75, that most invalid onsets of the shipped pipeline are oncoming or adjacent vehicles swallowed by the student ego-lane polygon [src: docs/handoff/HANDOFF_2026-11-25_session-8a9cfe99.md#L44-L46].
- The price is recall. V1 catches 53 valid threats against 97 for OURS (difference 44, CI 15 to 80). The lane-polygon lead that gives OURS its valid threats is also the source of most of its false level 1 warnings.
- On the PC path the other direction is smaller. Putting geo_hold and the lane polygon on the PC runs raises false per hour from 19.1 to 22.2 and the valid threats caught from 40 to 58; the change in false per hour is not measurable (OURS_PC - V2: -3.0, CI -9.9 to 3.4), while the change in valid threats is (-18, CI -37 to -4).
- The remaining factors (detector, tracker, range) matter less and only under one lead rule. With geo_hold, OURS has more false warnings than V2 (4.7 per hour, CI 0.3 to 9.4, a bound close to 0); with the corridor, V1 and OURS_PC do not differ on false warnings, and V1 catches 13 more valid threats (CI 4 to 24).
- The two effects do not add up: the lead rule changes false warnings by 9.4 per hour on one path and by an unmeasurable amount on the other. The audible false rate does not differ measurably in any of the five pairs.
- V1 and V2 are diagnostic rows, not products. The app keeps geo_hold; nothing in this section changes its default, which needs the separate steps of the protocol.

Sensitivity to the review and to batch b3. The registered rule keeps the earlier results as sensitivity rows [src: app_fps_protocol_v1.json#amendment_75.addendum_75e.rule] [src: app_fps_protocol_v1.json#amendment_75.addendum_75h.sensitivity_rows]. Table 6d gives, for the 11-segment systems, the estimate and the two threat-based metrics with the unreviewed labels, the reviewed labels, and the reviewed labels with b3. False warnings per hour change by at most 0.4 at each step. Valid threats caught and strict PPV rise from the unreviewed to the reviewed labels for the tier B systems, because the second labeller marked almost no threat developed; adding b3 changes them by one onset at most (SDI 80 to 79). They are the least reliable columns of Table 6, since they depend on who labels the threat flag. The one claim that changes with the label set is OURS against OURS_PC (see the paired claims above): the lower bound of the interval moves from 0.6 to 0.0 when b3 labels replace the nearest label of a few OURS onsets. With about 190 onsets on one drive day, a verdict whose bound sits at 0 should be read as borderline in both label states.

Table 6d. Effect of the owner review of clusters 501 to 984 and of batch b3 on the 11-segment systems. Each cell gives three values: unreviewed labels / reviewed labels / reviewed labels with b3 (the primary set).

| System | False level >= 1 per hour (estimate): unreviewed / reviewed / reviewed + b3 | Valid threats caught: unreviewed / reviewed / reviewed + b3 | Strict PPV: unreviewed / reviewed / reviewed + b3 |
|---|---|---|---|
| OURS | 27.2 / 27.2 / 26.9 | 96 / 97 / 97 | 0.50 / 0.51 / 0.51 |
| OURS_PC | 19.1 / 19.1 / 19.1 | 36 / 40 / 40 | 0.32 / 0.35 / 0.35 |
| OP | 1.1 / 1.1 / 1.1 | 12 / 16 / 16 | 0.60 / 0.80 / 0.80 |
| FP | 4.5 / 4.1 / 4.1 | 16 / 25 / 25 | 0.33 / 0.52 / 0.52 |
| LYNE | 17.5 / 17.5 / 17.2 | 59 / 78 / 78 | 0.34 / 0.44 / 0.44 |
| VCA | 18.8 / 18.4 / 18.4 | 44 / 54 / 54 | 0.31 / 0.37 / 0.37 |
| SDI | 17.2 / 16.8 / 17.2 | 62 / 80 / 79 | 0.29 / 0.37 / 0.36 |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems] [src: docs/reports/final_RP_data/a75_scores/score_reviewed.json#systems] [src: docs/reports/final_RP_data/a75_scores/score_full.json#systems].

### 5.2 CARLA

Table 6e. CARLA warnable episodes of the 8 systems that have a CARLA run (openpilot and flowpilot have none). The 38 imminent episodes are the families LBRAKE, REVEAL and CUTIN. "Warned" is the share of episodes with a warning before the impact; the median lead counts an episode without a warning as 0 s; G2 is the share with level 1 at least 2.0 s before impact and G1 the share with an audible warning at least 1.2 s before impact. The pedestrian family has 92 episodes. "NHTSA overall" is the result on the NHTSA test set (LVS, LVM, LVD) [src: docs/reports/final_RP_data/a75_scores/score_reviewed.json#systems.OURS.carla].

| System | Warnable episodes | Level 1 warned before impact | Median lead L1 (s) | Audible warned | Median lead audible (s) | Level 1 >= 2.0 s (G2) | Audible >= 1.2 s (G1) | Pedestrian level 1 warned | NHTSA overall |
|---|---|---|---|---|---|---|---|---|---|
| OURS | 38 | 0.58 | 0.9 | 0.53 | 0.6 | 0.00 | 0.00 | 0.00 | FAIL |
| OURS_PC | 38 | 0.58 | 0.9 | 0.53 | 0.6 | 0.00 | 0.00 | 0.00 | FAIL |
| LYNE | 38 | 0.71 | 1.0 | 0.47 | 0.0 | 0.00 | 0.08 | 0.00 | FAIL |
| VCA | 38 | 0.60 | 0.9 | 0.53 | 0.6 | 0.08 | 0.03 | 0.00 | FAIL |
| SDI | 38 | 0.63 | 1.1 | 0.45 | 0.0 | 0.05 | 0.05 | 0.00 | FAIL |
| VCA_A | 38 | 0.60 | 0.2 | 0.60 | 0.2 | 0.00 | 0.00 | 0.58 | FAIL |
| LYNE_A | 38 | 0.55 | 0.1 | 0.50 | 0.1 | 0.00 | 0.00 | 0.00 | FAIL |
| OADAS_A | 38 | 0.92 | 0.8 | 0.92 | 0.8 | 0.08 | 0.34 | 0.41 | FAIL |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

No system passes the NHTSA set. G2 and G1 are reached in at most 8 % of the imminent episodes by every system except OADAS_A, whose G1 is 0.34; OURS reaches neither G2 nor G1 in any episode. The rows of OURS and OURS_PC are identical. The pedestrian family is warned only by VCA_A (0.58) and OADAS_A (0.41). No paired bootstrap was run on CARLA, so no pair is called better or worse here.

### 5.3 On-device model latency of desktop-only projects

VCA, SDI and open-adas are desktop Python pipelines with no Android build. Only the latency of their models can be measured on the phone, with the benchmark activity on ONNX Runtime CPU (fp32, 4 threads), and it is reported as model latency, not as a pipeline run [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.other_projects_on_phone]. Each model ran in two passes of three runs; each run is 300 timed inferences after a warm-up. The device is a Samsung SM-A736B on battery (the charger was never connected in any run), and the thermal status was 0 at the start of the benchmark session [src: docs/reports/final_RP_data/a75_phone_bench/phone_bench.log] [src: docs/reports/final_RP_data/a75_phone_bench/vca_yolov10n_p1.json#runs.0.plugged_seen].

Table 7. Model latency on the Galaxy A73, ONNX Runtime CPU, two passes. Each cell is the median over the three runs of the pass of the run's p50 or p95. "Max thermal status" is the highest Android thermal status seen in any run of the model (0 = none, 1 = light, 2 = moderate).

| Model | Size (MB) | Pass 1 p50 (ms) | Pass 1 p95 (ms) | Pass 2 p50 (ms) | Pass 2 p95 (ms) | Max thermal status |
|---|---|---|---|---|---|---|
| VCA YOLOv10n (COCO, 640x640) | 9.4 | 104.0 | 106.6 | 109.8 | 111.3 | 1 |
| SDI YOLOX-nano (480x640) | 3.7 | 44.0 | 45.1 | 44.2 | 45.4 | 1 |
| SDI UFLD CULane (288x800) | 178.1 | 194.4 | 202.4 | 195.6 | 203.9 | 2 |
| SDI LapDepth LDRN (256x512) | 294.1 | 1579.1 | 1716.1 | 1590.4 | 1993.5 | 2 |

Source: [src: docs/reports/final_RP_data/a75_phone_bench/vca_yolov10n_p1.json#runs] [src: docs/reports/final_RP_data/a75_phone_bench/sdi_yolox_nano_p1.json#runs] [src: docs/reports/final_RP_data/a75_phone_bench/sdi_ufld_culane_p1.json#runs] [src: docs/reports/final_RP_data/a75_phone_bench/sdi_ldrn_depth_p1.json#runs] and the four pass 2 files with the same names.

Reading the table: the p50 of the two passes agrees within about 6 % for every model, so the medians are repeatable; the p95 of LDRN differs by 16 % between the passes (1716 and 1994 ms), so tail values of the slowest model are less stable. Only YOLOX-nano (about 44 ms, 23 Hz) and VCA YOLOv10n (about 105 to 110 ms, 9 to 10 Hz) are fast enough for a 10 Hz pipeline on the phone CPU; the lane model of SDI runs at about 5 Hz and the depth model LDRN at 0.6 Hz (about 1.6 s per frame), so a full SDI pipeline could not run in real time on this phone CPU. The thermal status rose to 2 on the two largest models, which is a sign that the long runs (hundreds of seconds) already throttle slightly. These are ORT CPU numbers. They are not comparable like for like with the app, whose detector runs on the GPU (LiteRT, 72 ms in the amendment 58 measurement) and whose lane model runs on the HTP (18.7 ms) [src: docs/handoff/HANDOFF_2026-11-25_session-8a9cfe99.md#L61-L63]; the ratio only gives a scale. Open-adas has no model of its own here (its weights are unavailable), so it has no row.

The same models were also timed on the PC GPU (RTX 5060 Ti, WSL), neural models only, 20 warm-up and 200 timed calls on real A73 frames, run alone, and the post-processing of the Python ports is reported separately [src: scripts/ext75/bench_runtime.py#docstring]. The script is the one registered for amendment 75; the repository does not record a check that no other GPU job was running.

Table 7b. Model latency on the PC GPU.

| Model (PC GPU) | p50 (ms) | p95 (ms) | Size (MB) |
|---|---|---|---|
| OURS D-d detector (YOLO11n, 960) | 7.22 | 12.42 | 5.5 |
| OURS lane student UFLDv2 800x320 (fp32 ONNX) | 5.55 | 7.48 | 109.1 |
| VCA YOLOv10n COCO (640) | 5.45 | 6.60 | 5.9 |
| VCA lane UFLD v1 CULane 288x800 | 4.98 | 5.77 | 178.1 |
| LYNE YOLOv8n Indian roads (320, squashed) | 5.09 | 12.71 | 6.2 |
| SDI YOLOX-nano 480x640 | 7.35 | 12.12 | 3.7 |
| SDI LapDepth 256x512 (visualisation only) | 44.30 | 73.98 | 294.1 |
| OP supercombo v0.11.2 | 5.35 | 7.01 | 60.9 |
| FP supercombo f2 | 3.69 | 4.97 | 56.7 |
| LYNE fusion port (Python, per frame, CPU) | 0.06 | 0.07 | n/a |

Source: [src: docs/reports/final_RP_data/a75_scores/runtime.json].

Reading the two tables together needs care. The PC GPU numbers are 6 to 40 times smaller than the phone CPU numbers of Table 7, but they come from different hardware and runtimes, so they are not a conversion factor, and the phone numbers are not derived from the PC ones (they are measured: amendment 74 for OURS, amendment 58c for OP and FP). On the PC every detector and both supercombo models take 3.7 to 7.4 ms at p50, so on this hardware the runtime of a single model does not separate the systems; only the LapDepth model of SDI (44.3 ms, used for visualisation only) is far slower. Open-adas has no model of its own here, so it has no row.

## 6. Side-by-side clips

For qualitative reading, 80 short clips were rendered from the logs of the systems themselves. Each panel shows the same video frame, with the boxes and the warning level that system wrote during its run. No system was run again to make the clips. There are four groups: OURS on the PC beside OURS on the phone; tier B systems under the same rule; tier A systems with their native rules, plus openpilot and flowpilot as text panels, since they log distance and speed and not boxes; and OURS, NAIVE and Lyne on the phone, side by side [src: C:/a75_sbs/README.md#Nhóm (tiền tố file)] [src: C:/a75_sbs/index.csv].

The windows are chosen by a fixed rule before looking at labels: the 16-second windows with the most systems warning at once (three windows per segment for the two phone-related groups, two for the other two groups), plus one quiet window with no warning as a control [src: C:/a75_sbs/README.md#Cách chọn cửa sổ]. The clips cover six segments of amendment 74. The README says the clips are not to be used to decide which system is better; the decision comes from the labelled metric tables [src: C:/a75_sbs/README.md#Lưu ý]. In this section the clips are used only to show what kinds of warning the systems produce: a lead box turning orange or red, with the distance and TTC in the panel header. They do not show the owner's labels. FPS runs on the phone were not screen-recorded, so that recording would not bias the timing [src: C:/a75_sbs/README.md#Lưu ý].

## 7. Limits

- One drive day. All A73 results come from one day of driving (2026-10-04), and all segments are from one phone and one camera mount.
- Labellers. The owner is the only final decider, and the earlier A73 labels are single-annotator too [src: app_fps_protocol_v1.json#amendment_74.limits]. A second person labelled clusters 501 to 984 and the owner reviewed them (Section 3.4). The two agree on the label (kappa 0.990) but not on threat developed (kappa 0.070), so every metric that uses the threat flag (valid threats caught, PPV, strict PPV, nuisance) depends on the labeller. The blind page removes system names but not the labeller's own habits. Cluster x75_0060 has no label.
- Unlabelled onsets. The 11-segment systems have no unlabelled onset except one of VCA_A, and LYNE_PHONE has none after batch b3. Only PHONE_OURS (4 onsets) carries unlabelled onsets, so the ratio estimate of addendum 75b applies to it.
- Label matching. Each onset takes the nearest label within 1 s over all label files, so a new label can replace the label of an onset of another system. Adding batch b3 changed seven systems (by at most 0.4 false warnings per hour) and moved the interval of OURS minus OURS_PC from 0.6 to 16.3 to 0.0 to 16.1. Claims whose bound lies near 0 are therefore label-set dependent [src: app_fps_protocol_v1.json#amendment_75.addendum_75h.finding].
- Radar label and small sample. On comma2k19 the label is radar TTC at most 4 s, which is a narrower question than the owner label. The OP and FP rows rest on 14 and 13 level 1 onsets and one or two level 2 onsets, so their false per hour has a wide interval. Only four hard-brake events exist.
- Home advantage. OP and FP were trained on comma2k19 and run on it; Lyne trained on Indian roads; VCA and SDI on COCO [src: app_fps_protocol_v1.json#amendment_75.fairness]. In the comma2k19 recordings openpilot was engaged, and whether its own forward collision warning is suppressed in that state was not verified [src: app_fps_protocol_v1.json#amendment_39d.openpilot_reference].
- Ports. The tier A rules of VCA and Lyne and the open-adas rule are re-implementations from source reading; the open-adas run uses our detector. A port can differ from the original in ways that were not checked. For Lyne only, a port-fidelity check against the phone run is reported without a gate (addendum 75c, parity_not_gate) [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.parity_not_gate].
- Desktop-only projects. VCA, SDI and open-adas were not run as phone pipelines; only the model latency is measured, so no claim about their phone behaviour is made.
- Age of the Lyne-ADAS commit. The commit used was made one day before the comparison [src: F:/ext75/COMMITS.txt#L2].
- Confounded factors. The ablation of amendment 76 separates the lead selection from the rest, but detector, tracker and range stay together because variant V3 could not be run. The lead rule effect differs by path (9.4 per hour on the phone runs, not measurable on the PC runs), so the effects are not additive and no single share is assigned to any factor.
- Tier A on comma2k19 and KITTI uses a camera model that the original projects were not built for; the VCA_A and OADAS_A rows mostly show that their range formulas do not fit the calibration, not that their ideas are wrong.
- Reference. The ekf_h TTC of OURS and the NAIVE baseline (raw box-scale TTC) follow the box-scale idea of Dagan et al. [Dagan2004] [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L90]. The comma2k19 dataset is [Comma2k19], the openpilot software [OpenPilot], and the IVBSS field test whose valid / invalid definition the labels follow [IVBSS2011].

## 8. What can be written now

Written now: how the comparison is built (two tiers, same frames and calibration, blind labels, registered claims rule), the comma2k19 radar-label and range tables (Tables 1 to 3), the KITTI table (Table 4), and the phone runtime of Lyne-ADAS beside OURS and NAIVE (Table 5). Also written now, from the final score with all owner labels (addendum 75h): the A73 comparison with its paired claims (Tables 6 to 6d), the descriptive CARLA table (Table 6e), the one-factor ablation of amendment 76 (Tables 6f and 6g) and the PC GPU latency (Table 7b). Nothing of this chapter is pending. The app commit of the OURS phone runs is not recorded; only the model hashes are.

