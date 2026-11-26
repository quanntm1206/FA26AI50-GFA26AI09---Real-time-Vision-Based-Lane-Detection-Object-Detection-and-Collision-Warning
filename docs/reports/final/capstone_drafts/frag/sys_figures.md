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
