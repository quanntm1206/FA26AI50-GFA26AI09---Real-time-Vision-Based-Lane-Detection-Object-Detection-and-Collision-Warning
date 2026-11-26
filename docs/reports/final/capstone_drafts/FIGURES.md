# FIGURES — specs for every figure (NOT drawn yet; to be drawn by code: script + CSV + PNG <=300 KB in charts/)

Existing data CSVs: data_amendments.csv data_c2k.csv data_carla.csv data_phone_runtime.csv 

---
## From base_figures.md
# base: figures and tables referenced (id | caption | data source | columns | chart script needed)

Charts are referenced as `charts/<name>.png` and must be drawn by code from the data below (the chart writer does this). The 17/11 figure origins are in C:/Users/Admin/Desktop/TASK 3/figs/figures_manifest.json; its "facts_part*" files were not found on disk, so real data files are listed here instead.

| id | caption | data file | columns / keys | script needed |
|---|---|---|---|---|
| charts/fig_train_lane.png (Fig 4.1) | Training loss of the three lane models on CULane | E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.json | key `data` (median loss per quarter epoch per model and seed); CLRNet epochs 0-9 only | yes |
| charts/fig_train_object.png (Fig 4.2) | Training of D1 and detector baselines | E:/wt_app_test/docs/reports/review2/charts/training_curves.json (key `runs`, copy of Ultralytics results.csv); baseline YOLOv8s seeds 29 and 43 at D:/FA26AI71_d4/results_seeds/runs/*/results.csv | epoch, mAP50-95, box_loss, val loss | yes. {{MISSING: D1 seed 17/29/43 results.csv paths; looked: D:/FA26AI71_d4/results_seeds, review2/charts/training_curves.json}} |
| charts/fig_object_a73.png (Fig 4.3) | AP7 on A73 folds, GT3c vs GT4 | D:/FA26AI71_d4/d5/gt4_table_v1.json | gt.{gt3c,gt4,gt4s}.{A,B}.{D1,D4_7c,D4_10c,Control}.{ap7,mean,std}; differences `.ci95`; R1 from D:/FA26AI71_d4/w2_decision.json folds.{A,B}.{D1,R1}.ap7.mean | yes |
| charts/fig_object_perclass.png (Fig 4.4) | Per-class AP of D1 on BDD val and A73 | E:/wt_app_test/docs/reports/review2/charts/seven_class.json | keys `classes`, `bdd`, `a73` (post-hoc seven-class; truth = pooled human review, GT3c era) | yes |
| charts/fig_confusion_a73.png (Fig 4.5) | Confusion matrix of D1, A73 fold B | E:/wt_app_test/docs/reports/review2/charts/object_failures.json | models.D1.confusion, fp_categories (conf 0.25, IoU 0.5; truth GT3c era) | yes |
| charts/fig_lane_culane.png (Fig 4.6) | CULane test F1 vs papers | E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json (summary.*.test = [mean, std]); paper values in the Task 2 charts folder data/paper_values_v1.json | use LaneATT paper 75.09 (stale_numbers.md), not the 75.13 stored in the data file | yes |
| charts/fig_kitti_replay.png (Fig 4.7) | Distance, TTC and warning, KITTI replay | E:/wt_app_test/docs/reports/app/kitti_replay_v1.json (keys runs, variants, decision_range, decision_ttc) and the tables in E:/wt_app_test/docs/reports/app/range_ttc_v13.md | AbsRel, TTC MAE, FCW P and R, false per minute per variant | yes |
| charts/fig_e1_corridor.png (Fig 4.8) | Warning precision and recall with and without corridor (E1) | {{MISSING: machine-readable E1 result (D:/FA26AI71_e1/e1_results_v1.json named in the Object report is not wired); looked: D:/FA26AI71_d4, E:/wt_app_test/docs/reports, Task2_Report_charts/ch5_assets}}. Values exist only in 17/11 text report_1117.md#L649-L650 | precision 0.024 to 0.619, recall 0.858, lane corridor recall 0.748 | yes, once data is located |
| charts/fig_v12_nuscenes.png (Fig 4.9) | Distance and TTC rungs on nuScenes | {{MISSING: results/v12 best_vs_paper tables J.3 and J.4 of the distance/TTC repository (branch exp/v12-ladder); looked: E:/wt_app_test, E:/wt_khang_proto, E:/wt_metric3d}}. Values only in 17/11 text report_1117.md#L654-L655 | AbsRel, MiD with 95% CI | yes, once data is located |
| charts/fig_bdd_imbalance.png (suggested, not referenced in text) | Class counts before and after RFS | E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json | train.instances, train_rfs.instances, rfs_info.repeat_factor | yes |

Tables in the chapters (each has a Source line): 2.1 CULane published, 2.2 COCO published, 2.3 open-source systems, 4.1 data sources, 4.2 splits, 4.3 imbalance, 4.4 test-set openings, 4.5 lane training, 4.6 version chain, 4.7 D1 args, 4.8 metrics, 4.9 CULane results, 4.10 student lane, 4.11 detector selection, 4.12 AP7 GT3c and GT4, 4.13 phone detector, 4.14 KITTI PC replay, 4.15 phone replay, 4.16 perception gates. None needs a chart script.

---
## From cmp_figures.md
# cmp figures and tables (ch4c_comparison_a75.md)

| Id | Caption | Data source file | Chart script needed |
|---|---|---|---|
| Table 1 | Level 1, comma2k19, radar label, 9 systems | E:/week_runs/a75/<SYS>_c2k_score.json (level1); copy in charts/data_c2k.csv | no |
| Table 2 | Level 2, comma2k19, radar label | same (level2) | no |
| Table 3 | Lead range against radar | same (lead_range_vs_radar) | no |
| Table 4 | KITTI replay, 7 systems | E:/week_runs/a75/<SYS>/kitti_score.json (variants[*].metrics) | no |
| Table 5 | Phone runtime: OURS, NAIVE, LYNE_PHONE | E:/week_runs/a74/runtime_74.json, E:/week_runs/a75/LYNE_PHONE_runtime.json; copy in charts/data_phone_runtime.csv | no |
| Table 6 | A73 owner-label metrics (placeholders) | E:/week_runs/a75/score.json (pending) | no |
| Table 7 | On-device model latency (placeholders) | E:/week_runs/a75/phone_bench/bench_raw/*.json (summary pending) | no |
| Figure 1 | False onsets per hour on comma2k19, level 1 and level 2, by system and tier, with exact Poisson 95 % intervals as error bars | charts/data_c2k.csv (columns system, tier, level, false_per_h, ci_low, ci_high, ppv, onsets, exposure_h, src) | yes: `charts/fig_c2k_false_per_h.png`. Spec: two panels (level 1, level 2) with the system order OP, FP, OURS_PC, LYNE, VCA, SDI, LYNE_A, VCA_A, OADAS_A; bars = false_per_h, whiskers = ci_low to ci_high; colour by tier (B or A); log y axis because VCA_A is above 100 per hour (use a symlog axis so the 0.0 of OP is drawn); annotate onsets n above each bar; no "better" wording in the title |
| Figure 2 | Phone runtime of OURS_PHONE, NAIVE_PHONE and LYNE_PHONE: mean FPS, lowest-run FPS, p95 frame time | charts/data_phone_runtime.csv (columns system, fps_mean, fps_min, p95_ms, src) | yes: `charts/fig_phone_runtime.png`. Spec: two panels; left grouped bars of fps_mean with a marker for fps_min; right bars of p95_ms; the caption must say that p95_ms is the total frame time for OURS and NAIVE and Lyne's own frame latency for LYNE_PHONE (not like for like) |

Both CSV files were written by `C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/d1df3c4a-d459-42cd-bf26-dac430105c45/scratchpad/cmp/mkcharts.py` from the score files (read only). Figure 1 shows the numbers of Tables 1 and 2; Figure 2 shows the numbers of Table 5.

---
## From sys_figures.md
# sys figures and tables (ch3 + ch5)

Chart scripts are written by the chart writer; this file gives data files, columns and, for the pipeline figure, the node and edge list.
All charts go to `E:/wt_report_drafts/docs/reports/final/capstone_drafts/charts/`.

## Figures

| Id | File | Caption | Data source | Chart script needed |
|---|---|---|---|---|
| Fig 3.1 | `charts/fig_pipeline_architecture.png` | The shipped AdasTest pipeline on the Galaxy A73: data flow, compute units and gates | spec below (Table 3.1 and Sections 3.3.1-3.3.12 of ch3) | yes |
| Fig 5.1 | `charts/fig_fps_ladder.png` | FPS 0-5 min and 5-20 min per variant, F0 to F13, with T10 and T15 lines | `E:/wt_app_test/docs/reports/app/app_fps_v1.json` | yes |
| Fig 5.2 | `charts/fig_thermal_v18.png` | Time share and frame rate by thermal status, four hot-phone runs | `D:/FA26AI71_d4/out/amend18/g3_thermal.json` | yes |
| Fig 5.3 | `charts/fig_runtime_74.png` | OURS against NAIVE: per-run FPS and p95 frame time, six segments | `E:/week_runs/a74/runtime_74.json` | yes |
| Fig 5.4 | `charts/fig_pc_phone_ladder.png` | False warnings per minute along the v28 PC-to-phone ladder, steps 0-5 | table in `E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md` lines 8-13 (values below) | yes |

## Tables referenced (ch5)

| Id | Caption | Data source |
|---|---|---|
| Table 5.1 | Runtime spike on the A73 (LiteRT 2.3.2) | `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json` key `amendment_1c.spike_6_litert2` |
| Table 5.2 | Detector latency figures and what each one measures | same file, plus report_1117 line 627 |
| Table 5.3 | Formats of the UFLDv2 student and the gates they faced | `amendment_1c.spike_7_qnn_htp`; vault `2026-11-10-lane-gpu-student-distill.md` |
| Table 5.4 | Int8 attempts | vault incidents and experiments of 2026-10-14 to 2026-10-16 |
| Table 5.5 | Runs behind each measurement | several, listed in the table |
| Table 5.6 | Frame rate by variant | `app_fps_v1.md` lines 15-24 and 72-75; `app_fps_v1.json` |
| Table 5.7, 5.8 | Hot-phone ABBA and thermal status shares | `thermal_fps_v18.md` lines 17-20 and 28-31 |
| Table 5.9 | Final KPI table | `final_kpi_v1.md` lines 28-37 |
| Table 5.10 | OURS and NAIVE runtime | `runtime_74.json` |
| Table 5.11 | Other systems' phone runtime (placeholders) | `E:/week_runs/a75/phone_bench/bench_raw/*.json` |
| Table 5.12 to 5.14 | PC-to-phone ladders and contributions | `pc_phone_ladder_v27.md`, `phone_gap_attribution_v28.md` |
| Table 5.15 | Alert tiers | protocol `prototype_v2_alerts`; `AlertSounds.kt`, `AlertTiers.kt` |
| Table 5.16 | Amendment 64 gate against result | protocol `amendment_64` |

## Fig 3.1 `fig_pipeline_architecture.png`: nodes and edges (draw by code, left-to-right, one row per compute unit)

Style: boxes coloured by compute unit (GPU = detector; HTP = lane model; CPU = everything else; gates drawn as diamonds or with a heavy border);
solid arrows = per-frame data; dashed arrows = state carried between frames or asynchronous snapshots. Title: "AdasTest pipeline (interactive default)".

### Nodes (id | label | unit | note)

| Id | Label | Unit | Note |
|---|---|---|---|
| IN | Input: camera or real-time clip replay (frame + capture time) | CPU | decoder converts frame N+1 while N is processed (replay_pipeline) |
| GPS | GPS fix and ego speed | sensor | used by lane_every, S12, imminent sound |
| OSM | Offline OSM road table (divided road?) | data | Geofabrik Vietnam extract, processed offline |
| THERM | Thermal policy app_v9 | CPU | caps 20 / 17 / 12 / 5 FPS at NONE / LIGHT / MODERATE / SEVERE |
| DSCH | Detector schedule `adaptive` | CPU | every 3rd frame no lead, 2nd with lead, every frame if TTC <= 4.0 s or range <= 15 m; gap <= 0.2 s |
| DET | Detector D-d, YOLO11n 544x960 TFLite fp16 | GPU | LiteRT GPU delegate |
| LSCH | Lane schedule `lane_every = speed` | CPU | once per about 3 m of travel, 2-8 frames |
| LANE | Lane student ufldv2s800_a13d2_htp (QDQ u16 / u8 per-channel) | HTP | ORT-QNN, CPU fallback off; own thread |
| LCS | LaneCleaner + LaneSmoother v2 | CPU | live lanes only |
| TRK | SimpleTracker (greedy IoU >= 0.3) | CPU | predicted boxes between detections |
| RNG | Range V2-M, Z = f_y H_near / h | CPU | per-class near-face heights |
| TTC | TTC: EKF-h + hysteresis | CPU | on 2.7 / 1.5 s, off 3.2 / 1.8 s, hold 0.5 s |
| G40 | TTC gate on40 | CPU, gate | drop if range unknown or > 40 m, or closing speed > 25 m/s |
| LEAD | Lead selection geo_hold | CPU | lane polygon, else GeoCorridor |X| <= 1.75 m, LeadHold 2.0 s |
| LVL | Warning level and onsets (0 / 1 / 2) | CPU | WarningEvents |
| S12 | S12 onset gate | CPU, gate | blocks a new onset on a divided road when closing > v_ego + 2 m/s and |v_lat| < 0.5 m/s |
| ALERT | Alert tiers and sound: ADVISORY, IMMINENT (TAILGATE off) | CPU | presentation only; imminent sound after 0.5 s hold, > 15 km/h, once per 3 s |
| OUT | Display and log (events, tracks) | CPU | `S12_BLOCK` rows for blocked onsets |

### Edges (from -> to | label | style)

| From | To | Label | Style |
|---|---|---|---|
| IN | DSCH | frame | solid |
| IN | DET | selected frames | solid (via DSCH) |
| IN | LSCH | frame | solid |
| DSCH | DET | run / skip decision | solid |
| LSCH | LANE | run / skip decision, frame | solid |
| GPS | LSCH | ego speed | solid |
| THERM | DSCH | FPS cap | dashed |
| THERM | LSCH | lane every 3 or 5 frames | dashed |
| DET | TRK | boxes, classes, scores | solid |
| LEAD | DSCH | lead present, lead TTC, lead range | dashed (feedback) |
| TRK | RNG | track boxes (height, class) | solid |
| RNG | TTC | range per track | solid |
| TRK | TTC | box-height history | solid |
| TTC | G40 | TTC and range of the lead | solid |
| LANE | LCS | lane points | solid |
| LCS | LEAD | latest lane snapshot (ego lane polygon) | dashed (asynchronous) |
| TRK | LEAD | ranged tracks | solid |
| LEAD | LVL | lead id | solid |
| G40 | LVL | gated TTC (level 0 if dropped) | solid |
| LVL | S12 | level 0 to >= 1 onset | solid |
| GPS | S12 | position, bearing, ego speed | solid |
| OSM | S12 | divided road flag | solid |
| S12 | ALERT | level after S12 (blocked onsets stay at 0) | solid |
| LVL | ALERT | level while held | solid |
| GPS | ALERT | ego speed (imminent sound filter) | solid |
| ALERT | OUT | tier, sound, log rows | solid |
| TRK | OUT | boxes for display | solid |
| LCS | OUT | lanes for display | solid |

Layout hint: three horizontal bands from top to bottom: object path (IN, DSCH, DET, TRK, RNG, TTC, G40), lane path (LSCH, LANE, LCS), decision path
(LEAD, LVL, S12, ALERT, OUT); THERM, GPS and OSM on the left edge as side inputs. Legend: GPU / HTP / CPU colours, gate border, solid and dashed arrows.

## Data and columns for the ch5 charts

### Fig 5.1 `fig_fps_ladder.png`
- File: `E:/wt_app_test/docs/reports/app/app_fps_v1.json`
- Rows: `variants.F0`, `F2`, `F3`, `F4`, `F7`, `F8`, `F11`, `F12`, `F13`, `F11U` (Table 5.6; F9, F0L, F12L, F12S exist in the file and are left out of the table)
- Columns: `fps_0_5min_mean` (bar 1), `warn_rate_5_20min_mean` (bar 2), `n_runs` (annotate; F11U = 1, mark as report only)
- Reference lines: y = 10 (T10, applies to `warn_rate_5_20min_mean`), y = 15 (T15, applies to `fps_0_5min_mean`)
- Order: as above; x labels F-names with one-line meaning (see Table 5.6 intro)

### Fig 5.2 `fig_thermal_v18.png`
- File: `D:/FA26AI71_d4/out/amend18/g3_thermal.json` (a list; one element per run: `G3_A1_F16_r1`, `G3_A2_F16_r1`, `G3_B1_F16_r1`, `G3_B2_F16_r1`)
- Columns per run: `by_status.<NONE|LIGHT|MODERATE|SEVERE>.time_share` and `.frame_hz` (SEVERE exists only for B1, B2), `frame_hz_mean`
- Plot: stacked bar of time share per status for each run, with the frame rate of each status as a text label or a second panel; label A = default app_v9, B = app_v10
- The existing `scripts/phone/thermal_fps_analysis.py` draws a version of this figure; the chart writer may reuse its layout but must draw from the json

### Fig 5.3 `fig_runtime_74.png`
- File: `E:/week_runs/a74/runtime_74.json`
- Columns: `OURS.per_run[].run`, `.fps`, `.p95_total_ms`; same for `NAIVE.per_run`
- Plot: two panels (FPS, p95 ms), x = the six run ids (use the segment id suffix), paired points OURS and NAIVE connected by a line; horizontal dashed lines at `fps_mean` of each arm
- Note on the figure: phone had a fan blowing; `hot_min` = 0 for every run

### Fig 5.4 `fig_pc_phone_ladder.png`
- Data (from `phone_gap_attribution_v28.md` lines 8-13; write them to `charts/data_pc_phone_ladder.csv` with the script):

```
step,label,false_per_min,precision,recall
0,PC D1 on PNG + ByteTrack,0.585,0.743,0.743
1,PC D-d on PNG,0.935,0.744,0.826
2,PC D-d on H.264 clips,1.052,0.724,0.844
3,phone detections + ByteTrack + geo_hold,1.403,0.611,0.827
4,phone geo_hold (SimpleTracker),1.637,0.583,0.827
5,phone default (app lead),1.637,0.510,0.709
```
- Plot: bars or steps of `false_per_min` with a horizontal line at 1.0 (KPI target, `final_kpi_v1.md` line 28); annotate the part contributions of Table 5.14 between steps
- Do not mix with ladder v27 (different scorer, see ch5 Section 5.4)

---
## From warn_figures.md
# warn figures and tables (ch4b_warning.md and appendix_amendments.md)

Charts are written by the chart writer; the warn writer only references `charts/<name>.png` and specifies the data. All data are read from the sources listed. No dataset or A73 images are used.

## Figures

| id | caption | file | data source | chart script needed |
|---|---|---|---|---|
| Fig. 4.B1 | Amendment timeline: the 75 keys of the warning protocol by date and recorded verdict | charts/fig_amendment_timeline.png | `charts/data_amendments.csv` (exists), columns `key, number, date, verdict, default_change`. Draw one marker per row: x = `date`, y = `number` (or a strip chart in key order), colour = `verdict` (PASS, FAIL, NOT PASS, descriptive, no verdict recorded, no result, withdrawn, absent). Mark rows whose `default_change` states a default change (26, 59 and the app-default rows). The row with `verdict` = absent (number 40) must be drawn as a gap; note that `amendment_39` has no parent key | yes |
| Fig. 4.B2 | Amendment 68: each arm as invalid onsets removed against valid threats lost, with the score = 0 line | charts/fig_arms_tradeoff.png | Table 4.B6 of ch4b: `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.pessimistic_level1` and `.optimistic_level1`, or the CSV `E:/wt_app_test/docs/reports/app/s12_v68_assets/a68_arms.csv`. Columns to plot: `arm`, `removed_pess`, `removed_opt`, `lost` (valid threats lost, 87 threats in total), line removed = 10 x lost (score 0). Arms: H1m, H1s, R13, R14, R15, R16, RE, RC | yes (a68_arms_tradeoff.png in s12_v68_assets is the project version; redraw in the shared style) |
| Fig. 4.B3 | Median audible lead time of the oracle, the oracle with perception (R1) and the app (R0), against the NHTSA lines | charts/fig_ncap_ladder.png | `app_fps_protocol_v1.json#amendment_72.result.pooled_median_lead_s` (keys R2_aud 1.0, R1_aud 0.0, R0_aud 0.0 and the level-1 keys R2_l1, R1_l1, R0_l1) and `#amendment_72.result.by_class`; NHTSA lines LVS 2.1, LVM 2.0, LVD 2.4 s and medians of GT TTC at the audible onset 1.07 / 1.01 / 0.88 s from `#amendment_71.result.audible` and `#amendment_71.source`. Columns: `label, value_s, kind` (kind = oracle / perception / app / nhtsa_line / measured_gt_ttc) | yes |
| Fig. 4.B4 | Closed-loop collision avoidance in CARLA: avoidance rate with lower bound, and false warnings per 10 minutes with the gate line at 1.0 | charts/fig_carla_closed_loop.png | `charts/data_carla.csv` (written by `charts/make_data_carla.py`), columns `variant, n, avoided, rate, cp_lower, fa_per_10min, ci_low, ci_high, src`. Left panel: rows with `n` filled (rate, error bar to `cp_lower`). Right panel: rows with `fa_per_10min` filled with `ci_low`..`ci_high` and a horizontal line at 1.0. Hatch the R30 rows and label "post hoc"; the tune / hold-out rows are not independent. `cp_lower` of the v1 rows and of the 34 / 34 row is computed (Clopper-Pearson, formula in the script header) | yes |

## Tables

| id | content | source |
|---|---|---|
| Table 4.B1 | KITTI false-warning candidates (amendments 17-35) | app_fps_protocol_v1.json, keys as tagged per row |
| Table 4.B2 | A73 suppressors and gates (amendments 41-48) | same |
| Table 4.B3 | Onset gates S9-S16 and S12 (amendments 49-63) | same |
| Table 4.B4 | S12 against S0, `stats_plan_v1` | app_fps_protocol_v1.json#stats_plan_v1.result |
| Table 4.B5 | CARLA with real lane models (amendments 54, 56, 57) | app_fps_protocol_v1.json#amendment_54 / 56 / 57 |
| Table 4.B6 | Amendment 68 arms | app_fps_protocol_v1.json#amendment_68.result_offline |
| Table 4.B7 | Imminent tier gates (amendment 64) | app_fps_protocol_v1.json#amendment_64.result |
| Table 4.B8 | CARLA collisions, app pipeline (amendment 65) | app_fps_protocol_v1.json#amendment_65.result_pc / result_phone |
| Table 4.B9 | NHTSA NCAP scenarios (amendment 71) | app_fps_protocol_v1.json#amendment_71.result |
| Table 4.B10 | Oracle ladder (amendment 72) | app_fps_protocol_v1.json#amendment_72.result |
| Table 4.B11 | ETTC (amendment 66a) | app_fps_protocol_v1.json#amendment_66.result |
| Table 4.B12 | CAMP (amendment 67) | app_fps_protocol_v1.json#amendment_67.result |
| Table 4.B13 | New signals (amendment 69) | app_fps_protocol_v1.json#amendment_69 |
| Table 4.B14 | Tailgating tier (amendment 70) | app_fps_protocol_v1.json#amendment_70.result |
| Table 4.B15 | Rider prior (amendment 73) | app_fps_protocol_v1.json#amendment_73.result |
| Table 4.B16 | Phone runtime OURS and NAIVE | E:/week_runs/a74/runtime_74.json |
| Table 4.B17 | Phone warning scores (placeholders, pending) | expected E:/week_runs/a74/compare_score.json (scripts/phone/compare_score.py) |
| Table 4.B18 | Closed-loop CARLA, v1 and v2.1 | E:/FA26AI71_Quan/artifacts/crash_eval_20261016/{crash_summary_v2.json,score3_test_highway_b1.0.json}; G:/My Drive/ADAS/results/crash_v21_20261019/{summaries,mix} |
| Appendix A table | Amendment register, keys 1-75 | appendix_amendments.md (index of this part); raw text in app_fps_protocol_v1.json; verdict categories in charts/data_amendments.csv |
