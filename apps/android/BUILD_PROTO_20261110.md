# Build: prototype 2026-11-10, depth test + curve-lane model (branch `proto/depth-lane-rfs-20261110`)

For an agent on another machine. Models are **not in git** (`apps/android/.gitignore` ignores `**/*.onnx`).
Get them from Google Drive `ADAS/prototype_20261110/` (parent folder
https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB). The sha256 values are also in
`prototype_20261110.sha256.json` there.

## 1. Model files -> `apps/android/app/src/marking2/assets/models/`
| File | sha256 | Variant |
|---|---|---|
| `clrnet-r18-rfs-s29.onnx` (47.4 MB) | `0885f6e3384ff6d9b48675baee8b462085edfdf17e7d4984f022ee88ad343ab4` | `clrnet800_rfs` = lane default of this branch |
| `clrnet-r18.onnx` (47.4 MB) | `a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4` | `clrnet800` (bench default) |

```powershell
Get-FileHash apps/android/app/src/marking2/assets/models/*.onnx -Algorithm SHA256
```

## 2. Build + unit tests (Windows, JDK 17, Android SDK)
```powershell
cd apps/android
.\gradlew.bat :app:assembleProtoDebug :app:testProtoDebugUnitTest
```
Expected: exit 0, 172 unit tests, 0 failures (includes `LaneVariantsProtoDefaultTest`).
APK: `app/build/outputs/apk/proto/debug/app-proto-debug.apk` (about 127 MB, both lane models inside).
Install: `adb install -r app-proto-debug.apk`.

## 3. Behaviour
- ProtoActivity without a `lane_model` extra uses `clrnet800_rfs` (`PROTO_LANE_DEFAULT` in `LaneVariants.kt`).
  Bench runs (`BenchExtras.LANE_DEFAULT`) still use `clrnet800`. Headless runs can pass `lane_model=clrnet800`.
- Base: `app/feat-lane-release-merge` (async lane, ThermalPolicy v4, yolo11n GPU detector).

## Model facts (measured, CULane VAL; the test split was not used)
- RFS = CLRNet-R18 trained with curve repeat-factor sampling (lane_curve_protocol_v1 C2, 3 seeds). It passed both gates:
  curve +2.75 points, full +0.37 points vs base (mean of 3 seeds).
- Deployed file (seed 29), app-path VAL F1: full 0.8106 / curve 0.6829, vs base 0.8054 / 0.6420.
- Not run yet: phone parity G1. The CLRNet lane model runs on the CPU (~375 ms/frame) and reaches the SEVERE thermal state
  in 2–5 min. For depth tests, lower the lane load or turn the lane model off.
