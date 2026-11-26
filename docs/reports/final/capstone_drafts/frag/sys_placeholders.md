# sys placeholders (ch3 + ch5)

| Placeholder | What | Producing script | Expected file |
|---|---|---|---|
| `{{SE_SECTION: app UI screens and workflow}}` | Section for the software-engineering writer (ch5, Section 5.1) | n/a | n/a |
| `{{SE_SECTION: packaging, CI/CD, monitoring}}` | Section for the software-engineering writer (ch5, Section 5.7) | n/a | n/a |
| `{{MISSING: D-d TFLite fp16 file size; ...}}` (ch3, Section 3.4.3) | D-d TFLite size. Now answered in ch5 Section 5.2.2: 5,397,928 bytes, read from the app build asset `E:/wt_app_test/apps/android/app/build/intermediates/assets/adastestDebug/mergeAdastestDebugAssets/models/yolo11n_e5_544x960_fp16_dd.tflite`. The orchestrator may replace the ch3 placeholder with that number and tag | n/a (file size) | the asset above |
| `{{BENCH_VCA_ORT_CPU_MS_P50}}` | Phone p50 per call, VCA YOLOv10n 640, ORT CPU 4 threads | raw runs `E:/week_runs/a75/phone_bench/bench_raw/vca_yolov10n_p1.json` and `_p2.json` (field `runs[].p50_ms`); script `E:/wt_app_test/scripts/ext75/bench_runtime.py` is the PC-side counterpart. Aggregation script not identified in the sources | `E:/week_runs/a75/phone_bench/bench_raw/vca_yolov10n_p*.json` |
| `{{BENCH_SDI_YOLOXNANO_ORT_CPU_MS_P50}}` | Same, SDI YOLOX-nano | same | `.../sdi_yolox_nano_p*.json` |
| `{{BENCH_SDI_LDRN_ORT_CPU_MS_P50}}` | Same, SDI LapDepth | same | `.../sdi_ldrn_depth_p*.json` |
| `{{BENCH_SDI_UFLD_ORT_CPU_MS_P50}}` | Same, SDI UFLD CULane | same | `.../sdi_ufld_culane_p*.json` |

Notes
- The raw A73 bench files exist (two passes per model); the table in ch5 stays as placeholders until the orchestrator fixes which pass or aggregation the A75 report uses. The PC GPU table `E:/week_runs/a75/runtime.json` (from `bench_runtime.py`) did not exist when this chapter was written.
- ch3 uses no A73_* placeholders. ch5 uses none either: the Lyne phone runtime is cited from `E:/week_runs/a75/LYNE_PHONE_runtime.json`.
