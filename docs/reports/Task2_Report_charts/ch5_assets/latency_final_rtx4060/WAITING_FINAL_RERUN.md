# FINAL latency re-run — readiness (2026-10-17)

## Can run now?
**Partial.** Local machine has:
- `D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt` + `result_yolov10s_seed17.json`
- venv with torch/ultralytics
- script `object_rv2/common/benchmark_latency.py`

## Still needed for a fair FINAL run
1. BDD100K det val images + `data.yaml` unzipped locally (zip may exist but path not confirmed on this laptop work dir).
2. Prefer also other machines’ `result_*.json` + `best.pt` collected under one `results_all/` if comparing all models (AGENTS.md RT-01).
3. Clean-measurement checklist: AC power, no other GPU job, Docker Desktop stopped, median of N, record clocks/power mode.

## Until then
Do **not** overwrite `latency_final_rtx4060_20261015` on Drive. Write a new dated folder when run completes.
