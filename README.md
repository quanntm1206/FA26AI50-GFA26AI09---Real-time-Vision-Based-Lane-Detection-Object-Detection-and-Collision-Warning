# Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance

A forward collision warning (FCW) that runs entirely on one mid-range phone camera, with no radar, together with the
evaluation code, registered protocol and data files behind the thesis.

Artificial Intelligence capstone project, FPT University, Fall 2026. Group/class **FA26AI50_GFA26AI09**.

**Naming.** Three ids refer to this one project: `FA26AI50` is the capstone group, `GFA26AI09` the class, and `FA26AI71`
the project id the work started under. `FA26AI71` stays in the local folder name, file names and older documents; it
was not renamed, so links in the history keep working.

| | |
|---|---|
| Team | Nguyen Tran Minh Quan (SE194342, team leader), Do Khang (SE196305), Nguyen Minh Triet (SE194257) |
| Supervisor | Nguyễn Xuân Huy, FPT University |
| External supervisor | Nguyễn Quốc Trung |
| Report, slides, datasets, model weights | [Submission folder on Google Drive](https://drive.google.com/drive/folders/19kJe5fRevw7wkZmnX79lzY4WZrmbIa8G) |
| Android APK | [Latest release](https://github.com/quanntm1206/FA26AI50-GFA26AI09---Real-time-Vision-Based-Lane-Detection-Object-Detection-and-Collision-Warning/releases/latest) |
| Device | Samsung Galaxy A73 (Snapdragon 778G: Adreno 642L GPU, Hexagon 770 HTP), one forward camera, no radar or LiDAR |

> [!WARNING]
> **Research prototype.** It was not validated for safety and must not be used to drive.

## Contents

1. [Problem](#problem)
2. [Research gap](#research-gap)
3. [Research questions and objectives](#research-questions-and-objectives)
4. [System](#system)
5. [Evaluation method](#evaluation-method)
6. [Results](#results)
7. [Limitations](#limitations)
8. [Team and roles](#team-and-roles)
9. [Repository layout](#repository-layout)
10. [Reproduce the numbers](#reproduce-the-numbers)
11. [Build the app](#build-the-app)
12. [License](#license)
13. [Weights, datasets and third-party code](#weights-datasets-and-third-party-code)
14. [Data protection](#data-protection)

## Problem

Production FCW systems use radar and a calibrated camera. This project studies the low-cost end: one phone camera that
runs the whole chain on the device, from lane and vehicle detection to the warning sound. The hard part is keeping false
warnings rare: drivers who meet frequent false alarms learn to ignore the system. Warning quality is therefore measured as
a pair, right and in-time warnings and wrong ones. A warning counts as valid when a vehicle is in the actual or intended
forward path at the moment of the warning, the definition used in the IVBSS field operational test.

Four difficulties shape the work:

- One camera gives no direct range. Distance and time to collision (TTC) come from box size and road geometry, so their
  error grows with distance and with unusual vehicles such as two-wheelers.
- The warning must follow the lead vehicle. A vehicle in the opposite carriageway or the next lane can look as close as
  the lead and close faster. In our data this is the largest source of false warnings.
- The phone is a constrained computer. Detector and lane model share it, and the frame rate that holds on a cool phone
  does not hold on a hot one.
- There is almost no ground truth on real roads. True range and true danger are not recorded on a phone drive, so a
  person judges each warning from the video.

**Problem statement.** Given one phone camera, the system must warn of a lead vehicle in time while keeping false
warnings low. We measure both under one self-registered protocol and report what does not work.

![Concept: an oncoming vehicle beyond the median falls inside the ego-lane polygon and gets a short TTC](docs/reports/final/capstone_drafts/charts/fig_teaser.png)

*Figure 1. Why a vehicle in the opposite carriageway causes a false warning (concept sketch, not measured data).*

## Research gap

The literature reports component metrics on other roads. Open-source projects publish no false-warning rate on a common
drive set, and we found no report of false warnings per hour for a phone-only pipeline.

| Work | Lane | Detect + track | Distance | TTC | FCW rule | Measured on a mid-range phone | False warnings / h on common drives |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CLRNet | ✓ | – | – | – | – | – | – |
| YOLOv8 + ByteTrack | – | ✓ | – | – | – | – | – |
| DistFormer | – | – | ✓ | – | – | – | – |
| Dagan et al. 2004 | ? | ✓ | scale | ✓ | ✓ | – | – |
| YOLOP | ✓ | ~ | – | – | – | – | – |
| openpilot | ✓ | ~ | ✓ | ~ | ✓ | – | – |
| Lyne-ADAS | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | – |
| **This project** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

✓ covered, ~ partly, – not covered, ? not stated.

## Research questions and objectives

| | Question |
|---|---|
| **RQ1** false warnings | Which signals reduce false warnings without losing real threats? |
| **RQ2** limits | Where does the warning rule lose time? |
| **RQ3** comparison | How does the pipeline compare with open-source systems under one protocol? |
| **RQ4** feasibility | Does it run in real time on a mid-range phone? |

General objective: build a single-camera FCW pipeline on a mid-range phone and evaluate its warning quality (right and
wrong warnings) under a self-registered protocol.

| | Specific objective |
|---|---|
| O1 | Measure the pipeline and its deployment on the phone. |
| O2 | Diagnose false warnings and test candidate fixes. |
| O3 | Compare with open-source systems under one protocol. |
| O4 | State the limits of the evidence. |

Contributions:

- C1. An end-to-end phone pipeline with a measured deployment.
- C2. A root-cause analysis of false warnings and a self-registered record of 79 amendments, most of them negative results.
- C3. One positive result, the map gate S12, reported as a hypothesis for a new drive.
- C4. A same-protocol comparison with six open-source projects and a one-factor ablation.

In scope: perception, warning logic, evaluation and on-device deployment. Out of scope: user interface, packaging,
service engineering, safety claims, imminent-collision warnings on real roads, and other cities and drivers.

## System

For each frame the pipeline outputs up to four lane boundaries and the ego-lane pair, tracked boxes of seven road-user
classes, a range and a TTC per track, and one lead vehicle with a warning level. Level 1 (TTC ≤ 2.7 s) is a visual
warning, shown as a yellow ADVISORY banner with a chime; level 2 (TTC ≤ 1.5 s) is an audible IMMINENT warning. The
detector runs on the phone GPU and the lane model on the phone neural processor (HTP). Besides the image, the pipeline
uses only the ego speed and, for one gate, the GPS position matched to an offline road table; no radar, LiDAR, vehicle
bus or network is used at run time.

![On-device inference pipeline: which model runs on which compute unit and where the gates sit](docs/reports/final/capstone_drafts/charts/fig_d1_pipeline.png)

*Figure 2. On-device pipeline: compute unit of each model and the gates on the warning path.*

Shipped defaults ([`AppDefaults.kt`](apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt)):

| Stage | Default | What it is |
|---|---|---|
| Detector | `D-d` (`544x960_fp16_dd`) | YOLO11n, LiteRT fp16 at 544x960 on the GPU, vehicles and riders, adaptive schedule |
| Lane | `ufldv2s800_a13d2_htp` | UFLDv2 800x320 student distilled from CLRNet-R18, QDQ with 16-bit activations on the HTP, ego-lane polygon |
| Range | `v2m` | visible-face height prior and box height |
| TTC | `ekf_h` | scale Kalman filter on box height, range gate 40 m (`on40`) |
| Lead vehicle | `geo_hold` | ego-lane polygon, geometric corridor fallback, hold |
| Onset gate | `s12` | divided-road filter from an offline OpenStreetMap table |
| Thermal policy | `app_v9` | frame-rate caps by Android thermal status (20 / 17 / 12 / 5 FPS) |

The warning chain was ported from the PC pipeline to Kotlin and checked for parity: the S12 gate matched its Python mirror on 246 of 246 decisions, and range and TTC on 16 of 16 KITTI sequences within 1e-5. KITTI runs at 10 Hz, so that check does not cover other frame rates (see [Limitations](#limitations), row 7). The detector stays
in fp16: int8 on the GPU cut latency by only 16 % (62.9 against 74.6 ms) and matched 0.77 of the boxes against a 0.95 gate,
and small box shifts matter because TTC comes from box height.

The model lineage (data, teacher, failed steps) is in
[`fig_d2_lineage.png`](docs/reports/final/capstone_drafts/charts/fig_d2_lineage.png), and the range, TTC and warning
module in [`fig_d5_distance_ttc.png`](docs/reports/final/capstone_drafts/charts/fig_d5_distance_ttc.png).

## Evaluation method

Warning quality was treated as a **self-registered programme of 79 amendments**. Before scoring, the candidate change,
data, metric, gate and decision rule were written to a version-controlled file; post-hoc steps are flagged. Most
candidates failed their gates, and the failures are kept because they are the evidence for what does not work.

| Aspect | Choice |
|---|---|
| Data | Ho Chi Minh City drive on the A73, 4.31 h of 1080p 30 fps video with 1 Hz GPS and IMU logs: 11 test segments (2.98 h), 4 development segments (1.33 h). KITTI tracking, CARLA and comma2k19 are replayed through the same code; nuScenes checks the range and TTC estimators offline. |
| Unit | Warning onsets, not frames: a frame where the lead level rises from 0 to at least 1. Levels 1-2-1-2 count as one onset. |
| Labels | Each onset labelled valid or invalid on the forward video (IVBSS definition); the owner is the final labeller. Cohen's kappa 0.990 on valid/invalid (a review concordance), 0.070 on whether a threat developed. |
| Main metrics | False level-1 warnings per hour with a Poisson 95 % interval; distinct valid threats caught; strict PPV. |
| Selection | Leave-one-segment-out (LOSO) score = invalid onsets removed − 10 × valid threats lost; it must be positive. |
| Statistics | Paired segment bootstrap, 10,000 resamples. |
| Device test | A-B-B-A runs on the phone for every change of a default. |
| Simulation | CARLA closed loop with the PC pipeline's own 3.5 s rule (not the app's rule) and NHTSA-style lead-vehicle scenarios. |

![Evaluation protocol: registration, offline selection, on-device test and default change, with the stop point at each gate](docs/reports/final/capstone_drafts/charts/fig_d4_protocol.png)

*Figure 3. Evaluation protocol, from registration to a change of the app default.*

The full register (every experiment, gate, result and amendment) is
[`docs/reports/app/app_fps_protocol_v1.json`](docs/reports/app/app_fps_protocol_v1.json). Report numbers are traced to
their source files in [`canonical_numbers.json`](docs/reports/final/capstone_drafts/canonical_numbers.json), and every
`[src: ...]` tag in the report sources is checked by
[`check_sources.py`](docs/reports/final/capstone_drafts/check_sources.py).

## Results

### Answers to the research questions

| Question | Answer | Evidence |
|---|---|---|
| **RQ1** false warnings | Other-lane vehicles inside the ego-lane polygon cause most false warnings. Of 43 candidate fixes, only the map gate S12 passed the LOSO gate on the test segments: false level-1 warnings 26.2 → 24.2 per hour (post-hoc bootstrap −2.02, 95 % CI −3.84 to −0.42) with 0 of 87 valid threats lost. It is a hypothesis for a new drive; the targets were not met. | weak to moderate |
| **RQ2** limits | The rule loses 1.4 s of warning time and perception 0.6 s; the audible level passes 0 of 7 NHTSA-style trials. | moderate |
| **RQ3** comparison | A trade-off, not a ranking: 97 valid threats caught at 26.9 false warnings per hour; the lead-selection rule is a measured lever. | moderate to weak |
| **RQ4** feasibility | The 10 Hz target is met in the registered cool-start replay (12.17 Hz, minutes 5 to 20); separate hot runs (9.81 and 6.89 Hz) lie outside that test. The 15 Hz target is not met (14.44 Hz at best). | moderate |

**Take-home.** Perception meets most of its accuracy gates on public benchmarks, yet the false warnings come from
choosing the lead vehicle. The one change that helped uses information from outside the image (a map of divided roads).
The result is a trade-off with stated limits and no claim of safety.

### Perception components against published methods

| Module | Ours | Published | Same protocol? | Reading |
|---|---|---|---|---|
| Lane, CULane test F1 | CLRNet-R18 79.14 ± 0.23 | 79.58 | yes | reproduced (−0.44) |
| | LaneATT-R18 74.95 ± 0.39 | 75.09 | yes | reproduced (−0.14) |
| | UFLD-R18 69.44 ± 0.10 | 68.40 | yes | reproduced (+1.04) |
| Lane, phone student | val F1 0.7685; app default (A73 fine-tune D2) 0.7707 | – | – | no published comparison |
| Object | D1, BDD100K val, 10 classes: mAP50 0.5849, mAP50-95 0.3332 | BDD100K model zoo mAP50-95: Faster R-CNN R50 31.04, best 36.11 | no | reference only |
| Tracking | BoT-SORT (TRK-01), KITTI 0011-0020: IDF1 0.7117, MOTA 0.6419 | BoT-SORT on MOT17: IDF1 79.5, MOTA 80.6 | no | other data, no claim |
| Distance | KITTI car, GT boxes: AbsRel 0.0787 [0.0766, 0.0811] | DistFormer 0.0997 | partly | lower; descriptive |
| | nuScenes, GT boxes: 0.1079 (zero-shot) | DistFormer + MoM 0.0813 (trained on it) | no | DistFormer ahead |
| TTC | optical expansion / TPCV rerun: MiD 73.6 / 39.3 | 75.00 / 42.84 | yes | scorer reproduced |
| FCW | 26.9 false level-1 warnings per hour | IVBSS 0.07 per hour (radar + camera) | no | context only |

Gate scorecard of the shipped components: lane student F1 0.7685 (gate ≥ 0.755368, pass); shipped detector D-d TFLite
mAP50 0.5788 (gate ≥ 0.5673, pass); visible-face range prior AbsRel 0.0997 → 0.0896 and scale Kalman TTC error
37.23 s → 0.60 s on 16 KITTI clips (pass). Failed or not met: lane line type 0.946 and lane change 0.94 (gates 0.95),
phone-detector fidelity 0.4201 (gate 0.4616), KITTI false warnings 1.637 per minute (target ≤ 1.0), PC pipeline
29.2 fps on an RTX 5060 Ti (gate ≥ 29.5).

### RQ1: where false warnings come from

On three labelled development segments (1.0 h), 62 of 107 onsets were invalid: 66 % oncoming vehicles or vehicles beyond
a median, 27 % side lane or road edge, 6 % cut-ins or an ego lane change. In 94 % the vehicle belonged to another lane
but lay inside the ego-lane polygon. Of 43 candidate fixes (KITTI rules, A73 suppressors, onset gates and signals, lane
models, earlier-warning rules), every rule using camera quantities alone failed its offline gate on the A73 data. S12
removed 6 of 78 invalid onsets with 0 of 87 valid threats lost (LOSO score +6), but it was the best of 14 rows scored
on reused test segments, one reclassified threat turns its score to −4, and its on-device A-B-B-A test failed.

### RQ2: warning time and closed loop

In NHTSA-style CARLA scenarios the audible warning fires at a true TTC of 0.88 to 1.07 s against a 2.0 to 2.4 s target,
so 0 of 7 trials pass, as the 1.5 s threshold implies. The threshold rule loses the most time (1.4 s), a design choice to
limit false alarms; perception loses 0.0 s for cars and 1.0 s for two-wheelers, whose distance is over-estimated by 30 to
73 %.

In a CARLA closed loop with the PC rule (TTC below 3.5 s in two frames, full braking 1.2 s after the first warning),
22 of 22 rear-end crashes at ≤ 50 km/h were avoided (Clopper-Pearson lower bound 0.846, gate ≥ 0.70). This is a rerun
of the same 22 episodes, not an independent test, and the rule missed the false-warning limit (1.41 per 10 min against
1.0). Simulation shows the potential of early warning; it does not validate collision avoidance of the app on real roads.

### RQ3: comparison with open-source systems

Six open-source projects (eight system rows over two tiers), our PC replay OURS_PC and the app OURS run on the same frames,
calibration and scorer. Tier A runs each project with its own models and warning rule; tier B passes its detections and
range through our warning rule. openpilot (OP) and flowpilot (FP) are tier B only.

| System | False L1 / h | Poisson 95 % CI | Valid threats caught | Strict PPV |
|---|--:|--:|--:|--:|
| OURS | 26.9 | 21.3 to 33.5 | 97 | 0.51 |
| OURS_PC | 19.1 | 14.5 to 24.8 | 40 | 0.35 |
| OP | 1.1 | 0.2 to 3.3 | 16 | 0.80 |
| FP | 4.1 | 2.0 to 7.3 | 25 | 0.52 |
| LYNE | 17.2 | 12.8 to 22.6 | 78 | 0.44 |
| VCA | 18.4 | 13.8 to 24.1 | 54 | 0.37 |
| SDI | 17.2 | 12.8 to 22.6 | 79 | 0.36 |
| LYNE_A | 22.3 | 17.2 to 28.5 | 35 | 0.30 |
| VCA_A | 9.5 (pessimistic; estimate 9.2) | 6.3 to 13.8 | 73 | 0.19 |
| OADAS_A | 39.5 | 32.3 to 47.9 | 28 | 0.13 |

OURS has more false warnings and catches more valid threats than OP, FP and VCA (a trade-off); against OURS_PC, LYNE_A and OADAS_A it catches more valid threats with no measurable difference in false warnings; against LYNE, SDI, VCA_A and PHONE_NAIVE it has more false warnings with no measurable valid-threat gain. Disclosed advantages for OURS: the detector and lane student were fine-tuned on A73 frames,
S12 was selected on the test segments, and most OURS onsets were labelled in earlier sessions not blind to the system.

The report gives these rates per minute: 26.9 per hour is 0.448 per minute. This OURS row applies the map gate as a PC copy
to the phone logs of the 11 test segments; the shipped app live on the phone gave 0.482 per minute on 6 segments.

![False warnings per hour against valid threats caught for every system](docs/reports/final/capstone_drafts/charts/fig_a75_scatter.png)

*Figure 4. False warnings per hour against valid threats caught: where each system sits on the trade-off.*

**Naive baseline on the same phone** (6 segments). PHONE_NAIVE, a box-scale TTC without `ekf_h`, `on40` and `s12`, has
fewer invalid-labelled onsets than PHONE_OURS (14.7 against 30.0 per hour pessimistic; paired difference 15.3, 95 % CI
4.06 to 29.46) and catches 63 against 69 valid threats, but has more nuisance onsets (17.8 against 1.4 per hour) and lower
strict PPV (0.48 against 0.56). The three missing parts were removed together, so none is isolated.

**Lead-rule ablation.** Replacing the lead rule with a corridor lead (V1) on the phone logs lowers false warnings from
26.9 to 17.5 per hour (difference 9.4, 95 % CI 3.0 to 17.4) but catches 53 instead of 97 valid threats.

### RQ4: throughput on the phone

| Condition | Processed frames/s |
|---|--:|
| Cool-start replay, minutes 5 to 20 (registered T10 test) | 12.17 |
| Cool-start replay, minutes 0 to 5 | 14.44 |
| Hot runs, whole-run means | 9.81 and 6.89 |

The real warning at 560 s that was lost on a hot phone is marginal (minimum TTC 2.77 s against the 2.7 s threshold). Rates are
processed frames from replays of one clip, not fresh TTC updates (the detector runs 6.77 calls/s in minutes 5 to 20);
latency was not measured.

![Frame rate along the optimisation ladder from CLRNet on the CPU to the shipped configuration](docs/reports/final/capstone_drafts/charts/fig_fps_ladder.png)

*Figure 5. Frame rate along the optimisation ladder, from F0 (CLRNet on the CPU) to the shipped F13, with the 10 and 15 Hz targets.*

### Demo

The field-UI prototype on the A73 replays four road segments (4 min 20 s): yellow means keep distance or watch ahead, red
means collision risk. The field UI is an illustration, not the evaluated system; its wheel paths are assumed.

![Selected level-1 warnings of the shipped app on the A73 drive, faces and plates blurred](docs/reports/final/capstone_drafts/media/fig_qualitative.jpg)

*Figure 6. Warnings of the shipped app on the A73 drive (faces and licence plates blurred with EgoBlur): (a) a valid
warning with a developing threat; (b), (c) invalid warnings.*

## Limitations

| # | Limitation | How we know | Consequence for the claims |
|---|---|---|---|
| 1 | One drive, one driver, one phone, one city, daytime; no hold-out | data description | No generalisation claim; S12 is a hypothesis |
| 2 | Labels depend on the labeller | kappa 0.070 on the threat flag; 0.990 is a review concordance | Every valid-threat figure is the owner's definition |
| 3 | Selection and multiplicity | S12 is the best of 14 rows scored on reused test segments; LOSO checks only the margin | Weak, post-hoc, borderline evidence; not confirmed on the device or out of sample |
| 4 | Our gates have limited power | LOSO gate on few threats; 5 imminent of 128; one marginal A-B-B-A event | A fail does not prove a cue useless; a pass does not prove an effect |
| 5 | The comparison is not level | OURS adapted to this drive; ports; tier B uses our rule | Read as a trade-off, never as a ranking |
| 6 | Causes are confounded | ablation paths differ in boxes and tracks; the naive baseline drops three parts at once | We cannot say which component causes the false warnings |
| 7 | The TTC filter rounds frame time to 0.1 s, but the detector feeds it about 6.8 times per second | simulation only, [`ttc_clock_sim.py`](scripts/phone/ttc_clock_sim.py): at 6.77 Hz and 8 m/s the median error of 1/TTC rises from 4.6 % to 7.3 %; the mean true TTC at the first level-1 warning goes from 2.71 to 2.69 s | TTC values are noisier than they need to be; not measured on the phone |

The real-road miss rate was not estimated. **No claim of safety is made**, nor any claim about imminent-collision
warnings on real roads or generalisation beyond one city.

Future work: a new drive day with another driver and phone, scored once under the registered rules; a lane or lead model
trained with explicit opposite-carriageway labels; raw-detection logging on the phone; a second labeller with a written
guideline for the threat flag; maps of divided roads beyond one city.

## Team and roles

| Member | Student ID | Role | Work |
|---|---|---|---|
| Nguyen Tran Minh Quan | SE194342 | Team leader | Lane detection; object detection and tracking used in the app; Android app integration and optimisation; protocol and evaluation |
| Do Khang | SE196305 | Member | Distance and TTC: the range estimator V2-M and the TTC filter EKF-h that the app ships, the v13 depth D5 (tested, not adopted) and the PC pipeline ([`Phân chia/Khang/IMPORTED_WORK.md`](Phân%20chia/Khang/IMPORTED_WORK.md)) |
| Nguyen Minh Triet | SE194257 | Member | Object detection and tracking (separate pipeline, not used in the results) |

Supervisor: **Nguyễn Xuân Huy**, FPT University. External supervisor: **Nguyễn Quốc Trung**.

Who did what, with the git evidence: [`CONTRIBUTORS.md`](CONTRIBUTORS.md). Per-member work areas and the shared integration contract are in [`Phân chia/`](Phân%20chia/README.md); the original task
split is in [`docs/assignments/`](docs/assignments/).

## Repository layout

| Path | Content |
|---|---|
| `apps/android/` | Android app (flavors `proto`, `adastest`, ...) and bench modules |
| `scripts/phone/`, `scripts/carla/`, `scripts/ext75/`, `scripts/lane/` | Replay, scoring, simulation and comparison code |
| `object_rv2/` | Detector training, export and TTC metrics |
| `src/adas_baselines/`, `configs/`, `notebooks/` | Baseline package, frozen configs and notebooks |
| `Phân chia/` | Per-member work areas (kept for the record of who did what) and the shared integration contract and gates; who did what, with the git evidence, is in [`CONTRIBUTORS.md`](CONTRIBUTORS.md) |
| `tests/` | Python tests |
| `docs/reports/app/app_fps_protocol_v1.json` | Registered protocol and amendments of the app study |
| `docs/reports/final_RP_data/` | Labels, score files and run logs behind the thesis numbers (`MANIFEST.json` has sha256) |
| `docs/reports/final/capstone_drafts/` | Report sources, figures and source checks |
| `docs/README.md` | Index of the documentation |
| `archive/` | Early app shell, drafts and inventories kept for the record ([`archive/README.md`](archive/README.md)); not used by the app or the thesis numbers |
| `apps/android/app/src/proto/assets/scenarios/` | The 10 blurred demo clips (151 MB) that the APK build packs as assets; kept in git so the APK builds from a clean clone |

## Reproduce the numbers

Needs Python 3.11 (CI uses 3.11; 3.10 to 3.12 are supported) and only the files in this repository (no video):

```powershell
python -m pip install -e ".[dev]"
python scripts/ext75/ch4c_tables.py
python -m pytest -q tests/ext75
python scripts/check_numbers.py
```

The same commands work in bash (Linux, macOS, WSL). `pyproject.toml` pins every package the tests import;
`requirements-lock-py311.txt` is the full `pip freeze` of the team's Python 3.11 environment, for anyone who wants the
exact set (`python -m pip install -r requirements-lock-py311.txt`). Code that reads data outside git takes its location
from environment variables, not from the team's drives: `QUAN_LANE_ARTIFACTS` (lane artifact tree),
`CARLA_ROOT` (CARLA 0.9.16 install), `ADAS_DEMO_HOME` (PC demo clips and recordings, default `~/adas_demo`).

`python -m pytest -q` runs the whole suite; tests that need datasets, weights or run folders outside git are marked
`needs_data` and skipped by default (`-m needs_data` runs them). [`scripts/INDEX.md`](scripts/INDEX.md) lists every
script with its purpose.

Integration gate tests (they need PyTorch, see `envs/`; some launch Linux shell scripts and need Linux or WSL):

```powershell
python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"
```

## Build the app

JDK 17 and the Android SDK (compileSdk 35, minSdk 29, arm64).

1. Download the model files (see [`weights/README.md`](weights/README.md)) and check their sha256.
2. Set `sdk.dir` in `apps/android/local.properties`.
3. Build and run the unit tests:

```powershell
cd apps/android
.\gradlew.bat :app:testProtoDebugUnitTest :app:assembleProtoDebug
```

On Linux or macOS: `cd apps/android && ./gradlew :app:testProtoDebugUnitTest :app:assembleProtoDebug`.
`apps/android/local.properties` is ignored by git.

The APK is written to `apps/android/app/build/outputs/apk/proto/debug/`.

The `s12` gate reads the offline road table `apps/android/app/src/proto/assets/osm_divided_hcm.bin` (4.4 MB, sha256
`1b82f40c…827a`, as recorded in the tracked header `osm_divided_hcm.json`). It is the same file the evaluated APK used and
it is packed into the APK at build time. It was built with `scripts/phone/osm_road_asset.py` from an OpenStreetMap extract
of the driven area (Ho Chi Minh City – Ba Ria-Vung Tau), and it holds OpenStreetMap roads only, no drive GPS. Without
GPS, or outside the table's area, the gate cannot block a warning. The table is © OpenStreetMap contributors and is
available under the Open Database Licence (ODbL) 1.0; see [`THIRD_PARTY.md`](THIRD_PARTY.md).

## License

The team's own code is licensed under the GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)),
Copyright © 2026 the team members listed above (see [`NOTICE`](NOTICE)). This licence covers only the team's code. Model weights, datasets and
third-party code keep their own licences (see below); BDD100K and CULane may be used for non-commercial research only.

The comparison scripts in `scripts/ext75/` re-implement the warning logic of the open-source systems for evaluation
only; they import none of their code. Each file names the upstream commit and the source lines it follows (for
example `scripts/ext75/vca_tiera.py` for Vehicle-CV-ADAS, GPL-3.0). We have no legal opinion on whether such a
re-implementation is a derivative work; where an upstream licence applies to these files, that licence governs them,
not the AGPL-3.0 grant above.

## Weights, datasets and third-party code

The 12 thesis models are stored in git (phone models in the Android asset folders, PC models in `weights/`); datasets are not. See [`weights/README.md`](weights/README.md) and
[`datasets/README.md`](datasets/README.md). Third-party code, models and data, including the open-source FCW systems
used as comparators (openpilot, flowpilot, open-adas, Vehicle-CV-ADAS, Lyne-ADAS, self-driving-ish), are listed with
their licences in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Data protection

The repository and its data are public because the thesis committee asked for it. The full raw road video and the
IMU logs are not released; the GPS tracks listed below are public.

The 10 built-in scenario clips shipped in the APK (`apps/android/app/src/proto/assets/scenarios/`) have faces and licence
plates blurred with Meta EgoBlur Gen2 (`scripts/ext75/blur_clip.py`, score threshold 0.05, boxes enlarged by 30 %), plus
hand-placed boxes for registration numbers painted on truck, bus and van bodies, which the plate model misses. Every clip was checked
by eye after blurring (one frame every 2 s, full-resolution crops of nearby vehicles); the per-clip blur logs are in
`scripts/demo/blur/`. Frame count, frame size, frame rate and duration are unchanged.

`apps/android/app/src/proto/assets/models/phone_models_manifest.json` and `int8_parity.json` record the path of the
export machine for provenance only. They are left exactly as shipped in the APK, so the repository matches the release.

This repository is **public**, at the committee's request. It contains the GPS track of the test drives: the parity-test fixture
`apps/android/app/src/testProto/resources/s12parity/s12_gps.csv.gz` and the 10 scenario tracks
`apps/android/app/src/proto/assets/scenarios/scenario_NN_gps.csv` (position, speed and heading once per second), so the
route and the time of each drive can be seen.

On 9 December 2026 the scenario clips from before blurring were removed from all branches and tags: each old clip was
replaced by its blurred version (`git filter-repo`), and the branches and tags that held them were force-pushed. The
release `adas-thesis-v0.5.2-20261207` now carries app 0.5.2b, which differs from 0.5.2 only in the blurred clips and
their sizes and checksums in `scenarios.json`. GitHub still keeps the old
commits in pull requests #6 and #7, so the old clips can still be downloaded there. Other copies made before that date may
also hold them.

EgoBlur runs on our own PC. Blurred frames of the A73 drive were sent to two cloud AI services during development:
Anthropic Claude and OpenAI ChatGPT/Codex.
