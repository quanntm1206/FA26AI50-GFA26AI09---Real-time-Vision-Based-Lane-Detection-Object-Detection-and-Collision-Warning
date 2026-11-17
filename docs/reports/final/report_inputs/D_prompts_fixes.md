# Corrections to the diagram prompts D2, D5, D6, D7 (`report/figs/diagrams/PROMPTS_DIAGRAMS.md`)

Only technical content is corrected; the style block is untouched. For each prompt: the statements that disagree with code or protocol, what the code says, and replacement text for the prompt. Statements not listed were checked and are consistent with the sources, or could not be checked (marked "not verified").

Sources used often (short names):
- `PROTO` = `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json`
- `KT` = `E:/wt_app_test/apps/android/app/src` (`proto/java/com/fa26ai71/adas/proto/` for the app pipeline, `main/java/com/fa26ai71/adas/marking/` for lane code)
- `QUEUE` = `E:/wt_app_test/scripts/phone/run_app_test_queue.ps1`
- `OBJ` = `docs/reports/object/FA26AI71_Object_Report.md`

---

## D2. `fig_d_phone_dataflow.png` (F13 data flow)

F13 is defined at `QUEUE:235`: `lane_model ufldv2s800_htp; thermal_policy app_v9; replay_pipeline on; det_schedule adaptive; lane_every speed; lane_smooth v2`, on top of the base config at `QUEUE:215` (`yolo11n_tflite_544x960`, `544x960_fp16`, backend `gpu`, `gpu_opts tuned`, `lane_mode async`). F13 sets no `range` or `ttc`, so the defaults apply.

| # | Statement in the prompt | Verdict | Evidence | Corrected text |
|---|---|---|---|---|
| 1 | "Distance (size prior / V2-M)" in the CPU lane | Wrong for F13 | `range` defaults to `app` = `RangeSizePrior`; `v2m` and `fuc` are opt-in. `KT/proto/RunConfig.kt:8-9` (doc), `:13` (default), `:35` (`?: "app"`); no range extra in `QUEUE:215-235` or in `docs/reports/app/app_fps_v1.json` (F13 entry, line 1289 on) | "Distance (class size prior)". Optional note: "V2-M / FUc: not used in F13". |
| 2 | "TTC (EKF-h)" | Wrong for F13 | `ttc` defaults to `app` = `TtcEstimator` on the lead's range history; `ekf_h` is opt-in. `RunConfig.kt:9` (doc), `:14` (default), `:36`. `KT/proto/depth/DepthTtcStage.kt:16-17` says the app variants are not computed in the EKF stage | "TTC (from the lead's range history)". |
| 3 | Thermal policy dashed arrows "to both schedules" | Wrong: it does not feed the detector schedule | `DetSchedule.interval/run/leadGapForces` are called with lead state only (`KT/proto/AdasPipeline.kt:242-244`). The thermal decision supplies `targetFps` to the frame gate (`KT/proto/ProtoActivity.kt:1094`, `:1168`) and `laneEveryNth` as minimum lane spacing (`ProtoActivity.kt:1268-1272`) | Draw the dashed arrows from "Thermal policy app_v9" to the frame input ("frame-rate cap") and to "Lane schedule" only. Keep the label "caps FPS and spaces the lane model when hot". |
| 4 | Thermal policy numbers (none in the prompt) | Add | `ThermalPolicy.kt:43` (dispatch), `:95` (`V9_CAPS = 20, 17, 12, 5, 2.5`), `:104-106` (one step lower when headroom >= 0.95; lane every 3 at NONE/LIGHT, every 5 at MODERATE/SEVERE). Same text at `PROTO:309` | Optional label inside the dashed box: "FPS cap 20 / 17 / 12 / 5 (none / light / moderate / severe); lane every 3 or 5". |
| 5 | Detector schedule outputs: "every 3rd frame: no lead vehicle", "every 2nd frame: lead vehicle in corridor", "every frame: lead TTC <= 4.0 s or range <= 15 m" | Correct | `KT/proto/DetSchedule.kt:11-12` (`BOOST_TTC_S 4.0`, `BOOST_RANGE_M 15.0`), `:17-20` (interval 1 / 2 / 3); `PROTO:161` | Wording: "no lead vehicle in the corridor" for the first output. |
| 6 | Detector schedule: nothing about the lead-gap guard or the skipped frames | Incomplete | With a lead, the detector also runs when the next frame would come more than 0.2 s after the last real detection (`DetSchedule.kt:32-35`, `PROTO:211`). On frames without detection, `SimpleTracker.predict` moves the boxes (constant velocity, at most 2 frames) and range / TTC are copied from the last real detection (`SimpleTracker.kt:85-90`, `KeyframeCarry` in `DetSchedule.kt`) | Add to the decision box: "lead detections at most 0.2 s apart". Add on the Tracker box: "predicts boxes on skipped frames". |
| 7 | Lane schedule: "once per ~3 m of travel (N = 2...8 frames)" | Correct, add one rule | `KT/proto/LaneSchedule.kt:12-22`; `withPolicy` takes the larger of the thermal spacing and the speed spacing; no speed or FPS gives N = 3; `PROTO:369` | Add: "never denser than the thermal policy asks". |
| 8 | Lane model drawn as a synchronous step in the frame flow | Imprecise | `lane_mode async` (`QUEUE:215`): the lane runs on its own thread and results arrive later; `ProtoActivity.kt:1271` "lane thread owns the lane state". The HUD interpolates between lane results (`PROTO:382`) | Draw the HTP box with an asynchronous arrow into "Lane cleaner v3 + smoother v2" and add "HUD interpolates between lane results". |
| 9 | "Lane cleaner + smoother v2" | Correct, version of the cleaner missing | Cleaner v3 (`PROTO:331`, `LaneCleaner.kt:19-20`), smoother v2 (`PROTO:378-383`) | "Lane cleaner v3 + smoother v2". |
| 10 | "Object detector D-b (TFLite fp16)" on "GPU (Adreno 642L)" | Correct, add details | `QUEUE:215`; `PROTO:5` (Adreno 642L, Hexagon 770 v68) | "Object detector D-b, YOLO11n 544x960 (TFLite fp16, LiteRT GPU delegate)". |
| 11 | "Lane student UFLDv2 (QDQ)" on "Hexagon HTP" | Correct, add details | `PROTO:241-243`, `:275` (onnxruntime QNN, u16 activations, u8 per-channel weights, HTP p50 about 19 ms) | "Lane student UFLDv2 800x320 (QDQ u16, ONNX Runtime QNN)". |
| 12 | "Camera or replayed video (30 fps)" | Source rate is right, processing rate is not 30 | The A73 clip is ~29.7 fps (`lane_events_protocol_v1.json`, `data.drives`); replay decodes on a 33 ms grid (`PROTO:320`). F13 processes 14.44 FPS in minutes 0 to 5 and 12.17 warning updates/s in minutes 5 to 20 (`docs/reports/app/app_fps_v1.md`, amendment 2 table) | "Camera or replayed video (30 fps source, about 12 to 14 frames processed per second)". |
| 13 | Logs: "run.json (config + model hashes)", "metrics.csv", "thermal.csv", "lanes.csv" | Correct, two more files | A run folder also holds `events.csv`, `headless.json`, `thermal_host.csv` (e.g. `D:/FA26AI71_lane_phone/official/stream_544x960_fp16_gpu_uncapped_async_clrnet800_default/`). `run.json` carries `model_sha` and `lane_sha256`. `lanes.csv` exists only with `lane_log on`, implied by `lane_smooth v2` (`PROTO:385`) | Optional: add "events.csv". |

---

## D5. `fig_d_lane_pipeline.png` (CLRNet, C16, road plane, state machine)

Sources: `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/lane_events_protocol_v1.json` (`LEP` below), `src/adas_baselines/app/lane_events.py` (`LE`), `docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md` (`LANE`), `docs/reports/task2/Task2_Report_charts/ch5_assets/model_sizes_v1.json` (`SIZES`).

| # | Statement | Verdict | Evidence | Corrected text |
|---|---|---|---|---|
| 1 | "Crop 800x320" | Imprecise | The model input is 800x320, but it is a crop of the frame with the top cut off, then resized. The app uses a top cut of 0.17 (`LEP`, `components_fixed.lanes`); the CULane training cut is rows >= 270 of 590 (`E:/wt_lane_student/scripts/lane/train_ufldv2_student.py:5`) | "Crop top of frame, resize to 800x320". |
| 2 | "small CNN (0.37 M params) x 3 seeds" | Wrong | 0.37 M parameters (1.48 MB) is the whole 3-seed ensemble file `marking_c16_ensemble.onnx` (`SIZES`, entry "C16 marking (3-seed ONNX)"; `LANE:249` "0.37 M params cho 3 seed"). One member is about 0.12 M | "C16: ensemble of 3 small CNNs (0.37 M parameters in total)". |
| 3 | "solid / dashed, single / double, or UNKNOWN" | Incomplete | Classes: solid single, solid double, broken single, broken double, mixed double (`KT/main/.../marking/MarkingCore.kt:27`); UNKNOWN when undecided (fail-closed, `LANE`) | "solid single / solid double / dashed single / dashed double / mixed double, or UNKNOWN". |
| 4 | "rule C4 + 5-frame vote" | Correct | `LEP`: "tau 0.5, C4 rule, f_min 0 ... per-side voter"; 5-frame voter in `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/summary.md:64` | Optional: "runs every 3rd frame" (`ch5_assets/pipeline_modules.json`, Lane row). |
| 5 | "Project boundaries to the road plane (camera profile)" | Correct, add geometry | `LEP` `crossing_v1.geometry`: per-session A73 camera profile plus pitch / yaw from the calibration sidecar; lateral offset fitted on ground points with x in [4, 15] m and evaluated at x = 5 m; vehicle width 1.80 m | Optional: "lateral offset at 5 m ahead". |
| 6 | "State machine, 0.5 s hold" | Imprecise: two different times | States CENTERED / NEAR_LEFT/RIGHT (margin < 0.30 m) / CROSSING_LEFT/RIGHT (margin < 0) must persist 0.3 s to be reported (`LE:64-65`). A lane change is declared when the boundary's lateral offset changes sign and the change persists 0.5 s (`LE:66`; `LEP` `lane_change_event`) | "State machine (state hold 0.3 s, lane-change event after 0.5 s)". |
| 7 | Outputs "LANE_CHANGE (crossed a dashed line)" and "VIOLATION_SOLID (crossed a solid line)" | Incomplete | Three severities: LANE_CHANGE (broken line, info), VIOLATION_SOLID (solid or double), CROSSING_UNKNOWN_MARKING (type unknown). Events carry a side (`_LEFT`, `_RIGHT`). An event means the vehicle centreline passes the ego boundary, not that a wheel touches the line (`LEP` `severity`; `LE:33-36`) | Three green outputs: "LANE_CHANGE (dashed line crossed)", "VIOLATION_SOLID (solid or double line crossed)", "CROSSING_UNKNOWN_MARKING (line type unknown)". |
| 8 | Dashed alternative "Phone: UFLDv2 student 800x320 (distilled from CLRNet)" | Correct | Distillation: `A_logs/ufldv2s800_student/README.md`. The app default lane model is still CLRNet RFS (F0, `PROTO:406`) | Add "(optional lane model, not the app default)". On the phone the student's lanes pass through lane cleaner v3 and smoother v2 before use (`PROTO:289`). Whether C16 runs on the student's lanes in F13 is not verified. |
| 9 | "CLRNet-R18 (ResNet-18), up to 4 lanes" | Correct | `LEP` (CLRNet-R18 ONNX 800x320); student keeps 4 lane slots (`ufldv2_student.py:16`) | none |

---

## D6. `fig_d_object_pipeline.png` (detector chain and runtime)

| # | Statement | Verdict | Evidence | Corrected text |
|---|---|---|---|---|
| 1 | "V1 YOLOv8s, 640" to "V2 infer at 960" to "V3 fine-tune at 960" | Correct | `OBJ` section 2: YOLOv8s at 640 0.2999 mAP50-95 (10 classes); at 960 0.3199; fine-tuned at 960 0.3306 | none |
| 2 | "V4 = D1: + Repeat-Factor Sampling (t = 0.2)" | Correct | `OBJ:216` (D1 = YOLOv8s fine-tuned at 960 on BDD100K RFS); t = 0.2, repeat cap 4: `docs/reports/review2/Object_Review2_FA26AI71.md:73`. `docs/reports/final/stale_numbers.md:29` notes that t = 0.2 is the team's choice, not LVIS's | Optional: "t = 0.2 (our choice)". |
| 3 | "D4 / D4-7c: + Vietnamese human labels (not accepted)" | Incomplete | D4 = human + silver (automatic) A73 labels, ignore mask, 10 classes; D4-7c = 7 classes, pre-registered; both not accepted (`OBJ:225`, `:229`). The next step R1 = D4-7c recipe at 1280 is accepted, provisionally (`OBJ:45`, `:258`) | Add a box after D4-7c: "R1: D4-7c recipe at 1280 (accepted, provisional)". Change the D4 box to "+ reviewed and automatic Vietnamese labels, ignore mask". |
| 4 | Arrow from D1 to "D-b: YOLO11n student 544x960 for the phone" | Wrong | D-b starts from the stock `yolo11n.pt`, not from D1, and is not distilled (`A_logs/D-b/args.yaml:3`, `:87`). It uses D1's training recipe on the same BDD RFS list, 7 classes (`E:/wt_e5/object_rv2/e5/e5.py:30-35`; `plan_locked.json` question: "nano detector students trained with the D1 recipe") | Draw D-b from "BDD100K RFS list" and a "D1 recipe" label, not as a branch of D1's weights. Optionally add D-a (YOLO26n, not chosen) and D-d (+ fold A, tested on fold B). |
| 5 | Data source "BDD100K (7 classes)" | Imprecise | The BDD pack has 10 classes; D1 and D4 train on 10, D4-7c, R1 and the E5 students on 7 (`OBJ:54`, `:60-62`; `plan_locked.json` `classes`) | "BDD100K (10 classes; 7 used for D4-7c, R1, D-b)". |
| 6 | "A73 drive: 597 human-labelled frames (2 folds) + automatic labels with ignore mask" | Imprecise | 597 frames = 400 A73 + 197 from a second dashcam, one drive on 2026-10-04 (`OBJ:64-67`); reviewed by people and later agents (`OBJ:68`, `:81-84`); folds by session (23 groups, see `C_folds.md`); automatic (silver) pool 6,064 frames (`OBJ:72-73`) | "Vietnam drive 2026-10-04 (A73 + dashcam): 597 reviewed frames in 2 session folds; 6,064 automatic frames with ignore mask". |
| 7 | Runtime "Vietnamese remap rule (motorcycle <-> bicycle, rider <-> pedestrian)" | Wrong direction | One-way rules: a pedestrian at least 50 % inside a motorcycle or bicycle box becomes rider; a bicycle at least 40 px tall becomes motorcycle (`Phân chia/Integration_Triet_Khang/dataset/a73/a73_silver_v3.py:100-130`; tests `gates/tests/test_vn_remap.py:22-51`). For D4 weights only the rider rule is used ("rider-only", `object_rv2/parallel_pipeline/parallel_runner.py:133-136`, `:507-509`) | "Vietnamese remap rule: pedestrian inside a two-wheeler becomes rider; tall bicycle becomes motorcycle". |
| 8 | "Tracker (ByteTrack)" | Wrong for the PC pipeline | BoT-SORT at 960 is the runtime tracker; ByteTrack at 640 is the baseline it was compared to (IDF1 0.7117 vs 0.7068) (`OBJ:43`, `:143-145`; `object_rv2/export/make_pipeline_object.py:102` `"tracker": "botsort"`). The phone uses `SimpleTracker` (IoU greedy) | "Tracker (BoT-SORT; phone: SimpleTracker)". |
| 9 | Runtime order Detector, remap, tracker | Consistent with the runner | `parallel_runner.py:178-183`: the remap is applied directly to the detector output of each frame | none |
| 10 | Runtime stops at "Tracks with class and box history" | Incomplete, optional | After tracking: vehicle-type classifier on car / truck crops, range from box height, lead selection, TTC (`OBJ:54-57`) | Optional extra boxes. |

---

## D7. `fig_d_teacher_student.png` (phone models against PC models)

| # | Statement | Verdict | Evidence | Corrected text |
|---|---|---|---|---|
| 1 | Arrow D1 to D-b labelled "distillation or simplification" | Wrong label | D-b is a smaller detector trained with the same recipe, no distillation (`A_logs/D-b/args.yaml:87` `distill_model: null`) | "same recipe, smaller network (no distillation)". |
| 2 | Arrow CLRNet-R18 to UFLDv2 student | Correct | KL distillation to CLRNet outputs, weight 0.25 (`A_logs/ufldv2s800_student/README.md`) | "distillation (KL to CLRNet, weight 0.25) + CULane labels". |
| 3 | Arrow FUc to "Size-prior / V2-M distance" | Wrong label and wrong right-hand box | Nothing is trained: the app's default range is the class size prior only (`RunConfig.kt:8-9`, `:13`); V2-M and FUc are opt-in in the app. FUc (size cue fused with a road-plane cue) is the PC product's range | Right box "Class size prior"; arrow label "simplification (no learning)". |
| 4 | Left column "PC teachers": D1 detector | Check the name | D1 is the reference for A73 comparisons (`OBJ:216`); R1 (D4-7c recipe at 1280) was accepted later as provisional (`OBJ:45`). The E5 gate compares against D1 (`plan_locked.json` `D1_mAP50_same_classes` 0.6293) | Keep D1; optional footnote about R1. |
| 5 | Layer A "BDD100K validation (mAP50)", "CULane validation (F1)", "KITTI replay (AbsRel, TTC MAE, warning F1)" | Correct | D-b TFLite 0.5748 against gate 0.5673 (`A_logs/D-b/result.json:43`); student 0.7686 against gate 0.755368; KITTI replay FCW F1, TTC MAE (`PROTO:155-158`) and AbsRel (`docs/reports/app/app_test_protocol_v2.json:78`) | none |
| 6 | Layer B "agreement with the teacher (object mAP50 vs teacher, lane per-frame agreement, range AbsRel vs FUc)" | Partly not supported | Lane: per-frame agreement with CLRNet on the A73 clip exists (G3_frame, F13 0.843 vs F12L 0.856; `PROTO:387-391`; `docs/reports/app/app_fps_v1.md`). Object: phone-vs-PC parity of the same D-b model (99.5 % of boxes matched, `OBJ` summary; `docs/reports/e5/E5_report.md:57` table) and AP7 against reviewed labels on A73 fold B (D-d vs D-b +0.074, `OBJ:48`); I found no "mAP50 vs teacher" metric. Range "AbsRel vs FUc" on A73: not found in the files searched (`PROTO`, `app_fps_v1.md`, `E5_report.md`) | Replace the three examples by what exists: "object: phone vs PC parity of the same model, AP7 on reviewed A73 frames; lane: per-frame agreement with CLRNet (G3_frame); range: not measured against FUc (unverified)". |
| 7 | Note "Fidelity != accuracy: A73 clips have no ground truth" | Too broad | The 597 A73 / dashcam frames have reviewed object labels (`OBJ:68`, `:81-84`). The long A73 clips used for the app runs have no ground truth for lane or range. Lane crossings have silver labels reviewed by Claude with a user spot check (`LEP` `silver_ground_truth`) | "Fidelity != accuracy: the A73 drive clips have no ground truth for lanes and range (objects: reviewed labels on 597 frames only)". |

---

## Out of the four requested prompts, one item seen on the way

D1 (`fig_d_system_overview.png`) lists "EKF-h TTC" and "Size-prior range (V2-M optional)" for the Android app. The first does not match the F13 configuration (see D2 rows 1 and 2); the second is right. `docs/reports/app/app_test_protocol_v2.json:71` discusses a FUc plus EKF-h pairing as a candidate, but the F13 runs did not use it.
