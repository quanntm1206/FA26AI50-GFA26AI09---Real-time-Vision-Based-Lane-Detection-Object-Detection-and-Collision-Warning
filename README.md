# Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance

Capstone project **FA26AI50** (group FA26AI50_GFA26AI09). The repository name keeps the earlier project id `FA26AI71`.

An Android prototype that runs lane detection, road-user detection and forward collision warning (FCW) on one phone
(Samsung Galaxy A73) with one forward camera and no radar, plus the PC evaluation code behind the thesis.

**Research prototype. It was not validated for safety and must not be used to drive.**

Report, slides, datasets and model weights: [submission folder on Google Drive](https://drive.google.com/drive/folders/19kJe5fRevw7wkZmnX79lzY4WZrmbIa8G).
Android APK: [latest release](https://github.com/quanntm1206/FA26AI71-vision-adas/releases/latest).

## What the shipped app runs

Defaults are in `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt`.

| Stage | Default |
|---|---|
| Detector | `D-d`: YOLO11n, TFLite fp16 544x960, LiteRT GPU, adaptive schedule (`544x960_fp16_dd`) |
| Lane | UFLDv2 800x320 student distilled from CLRNet-R18, QNN HTP (`ufldv2s800_a13d2_htp`) |
| Range | `v2m`: class height prior and box height |
| TTC | `ekf_h`: EKF on box height, range gate 40 m (`on40`) |
| Lead vehicle | `geo_hold`: ego-lane polygon, geometric corridor fallback, hold |
| Onset gate | `s12`: divided-road filter from an offline OpenStreetMap table |
| Thermal policy | `app_v9` |

## Results in one place

These are the headline statements of the thesis abstract; read the thesis for definitions, intervals and limits.

- On 2.98 h of labelled test driving, the `s12` filter lowered false warnings from 26.2 to 24.2 per hour. The 17.2 per hour
  benchmark, set after the results, was not met. `s12` remains a hypothesis for a new drive (it failed its on-phone test).
- Among ten configurations on the same drive, the PC replay of the shipped app had the most warnings labelled as involving a
  developing threat (97) and the second-highest false-warning rate (26.9 per hour).
- In cool-start replay the phone met the 10 frames-per-second target but not the 15.
- One driver, one city, one phone, daytime; threat labels depended on the labeller; the real-road miss rate was not estimated.

## Layout

| Path | Content |
|---|---|
| `apps/android/` | Current Android app (flavors `proto`, `adastest`, ...) and bench modules |
| `scripts/phone/`, `scripts/carla/`, `scripts/ext75/`, `scripts/lane/` | Replay, scoring, simulation and comparison code |
| `object_rv2/` | Detector training, export and TTC metrics |
| `src/adas_baselines/`, `configs/`, `notebooks/` | Baseline package, frozen configs and notebooks |
| `Phân chia/` | Per-member work areas and the shared integration contract and gates |
| `tests/` | Python tests |
| `docs/reports/app/app_fps_protocol_v1.json` | Registered protocol and amendments of the app study |
| `docs/reports/final_RP_data/` | Labels, score files and run logs behind the thesis numbers (`MANIFEST.json` has sha256) |
| `docs/reports/final/capstone_drafts/` | Report sources and checks |
| `docs/README.md` | Index of the documentation |
| `archive/` | Early app shell, drafts and inventories kept for the record ([`archive/README.md`](archive/README.md)) |

## Weights and datasets

Neither is stored in git. See [`weights/README.md`](weights/README.md) and [`datasets/README.md`](datasets/README.md).
Third-party code and data are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Reproduce the comparison tables

Needs Python 3.12 and only the files in this repository (no video):

```powershell
python scripts/ext75/ch4c_tables.py
python -m pytest -q tests/ext75
```

Integration gate tests (some launch Linux shell scripts and need a Linux or WSL environment):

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

The APK is written to `apps/android/app/build/outputs/apk/proto/debug/`.

The `s12` gate reads the offline road table `apps/android/app/src/proto/assets/osm_divided_hcm.bin` (4.4 MB, sha256
`1b82f40c…827a`, as recorded in the tracked header `osm_divided_hcm.json`). It is the same file the evaluated APK used and
it is packed into the APK at build time. It was built with `scripts/phone/osm_road_asset.py` from an OpenStreetMap extract
of the driven area (Ho Chi Minh City – Ba Ria-Vung Tau), and it holds OpenStreetMap roads only, no drive GPS. Without
GPS, or outside the table's area, the gate cannot block a warning. The table is © OpenStreetMap contributors and is
available under the Open Database Licence (ODbL) 1.0; see [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Data protection

Raw road video and GPS/IMU logs are not released with the thesis.

This repository is **private**. One parity-test fixture,
`apps/android/app/src/testProto/resources/s12parity/s12_gps.csv.gz`, holds the GPS track of the test drive. Do not make
the repository or an export of it public with that file or its history.
