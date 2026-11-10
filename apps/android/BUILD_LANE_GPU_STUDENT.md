# Build: AdasProto + lane student on the phone GPU (branch `app/exp-lane-ufld-gpu`)

For an agent on another machine. Models are **not in git** (`apps/android/.gitignore` ignores `**/*.onnx` and `**/*.tflite`).
Get them from Google Drive folder `ADAS` (https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB).
Check every sha256 after the download.

## 1. Model files -> `apps/android/app/src/marking2/assets/models/`
| File | Drive | sha256 | Used by |
|---|---|---|---|
| `ufldv2s800_student_float16.tflite` (54.6 MB) | `ADAS/lane_student_gpu_20261110/` | `3cfe458aa2770e537d9043c2617fb402e82254397a7a40008fad829e3666d2b4` | variant `ufldv2s800_gpu` (student, GPU delegate) |
| `clrnet-r18.onnx` (47.4 MB) | `ADAS/prototype_20261110/` | `a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4` | variant `clrnet800` (default, CPU) |

```powershell
Get-FileHash apps/android/app/src/marking2/assets/models/* -Algorithm SHA256
```
The app checks the sha256 when it opens a model. A wrong file gives `MODEL_HASH_MISMATCH` and that lane variant does not load.

## 2. Build + unit tests (Windows, JDK 17, Android SDK)
```powershell
cd apps/android
.\gradlew.bat :app:assembleProtoDebug :app:testProtoDebugUnitTest
```
Expected: exit 0, 173 unit tests, 0 failures. APK: `app/build/outputs/apk/proto/debug/app-proto-debug.apk`.

## 3. Run the student on the phone
- Default lane model is still CLRNet (`clrnet800`, CPU). The student is chosen by name:
  `scripts/phone/push_bench.ps1 -LaneModel ufldv2s800_gpu ...` (headless extra `lane_model=ufldv2s800_gpu`).
- `UfldV2GpuLaneRuntime` uses the LiteRT GPU delegate and falls back to XNNPACK 4 threads.
  `results.json` / `headless.json` record `lane_backend`. A run counts (gate G5) only when `lane_backend == gpu`.

## Model facts (measured, CULane VAL; the test split was not used)
- Student: ResNet18 row-anchor (UFLDv2 style), 72 CLRNet prior rows, grid 100, FC hidden 512, input 800x320 NHWC BGR/255.
- Training: stage 2 distillation from CLRNet (weight 0.25, chosen on VAL, seed 17). Deployed = seed 43, epoch 20.
- App-path VAL F1 of this fp16 file: full **0.7687**, curve 0.6298 (CLRNet base: 0.8054 / 0.6420). Gate G2prime >= 0.7554: PASS.
- B0 spike on the A73: 70/70 nodes on the GPU delegate, infer p50 about 70 ms (CLRNet CPU about 282 ms).
- Not measured yet on the phone with these trained weights: G5, G1 parity, G3 lane events, G4 detector slowdown, energy.

Protocol: `docs/reports/lane/phone_lane_ufld_student_protocol_v1.json` (branch `lane/exp-ufld-student-gpu`).
Export: `scripts/export_lane_student_tflite.py` (same branch).
