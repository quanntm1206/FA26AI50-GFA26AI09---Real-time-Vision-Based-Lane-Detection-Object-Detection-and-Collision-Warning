# FA26AI71 Android research MVP

This module is the fail-closed Android shell for the Week 3-10 plan.

## Build

On Windows, use the repository wrapper because the workspace path contains
Unicode and commas:

```powershell
pwsh -NoProfile -File ..\scripts\android_build.ps1
```

On POSIX:

```bash
bash ../scripts/android_build.sh
```

The debug APK is generated at `app/build/outputs/apk/debug/app-debug.apk`.

## Runtime inputs

- Import a strict JSON camera profile. Both the Python `CameraProfile` shape in
  `configs/lane/camera_profile.example.json` and the extended Android metadata
  fields are accepted.
- Place the frozen ONNX artifacts in `app/src/main/assets/models/` as
  `object_detector.onnx` and `lane_detector.onnx` only after parity validation.
- The app never fabricates range, TTC or lane centimetres. Missing assets or an
  invalid calibration keep `METRIC OFF` and display null values.

## Current boundary

The shell includes CameraX latest-frame capture, IMU capability/timestamp
logging, calibration import, contract v2 models, range fusion, lane warning
logic and an ONNX Runtime session boundary. Model-specific preprocessing,
decoding, overlays and device acceptance evidence remain Week 4-8 work.
