# LATENCY_ADMIN_SOP (G-LAT unblock)

Updated: 2026-10-18T11:42:59.723666+00:00

## Required (human, elevated)
1. Open **Admin** PowerShell.
2. `nvidia-smi -lgc <min>,<max>` using device max from `nvidia-smi -q -d CLOCK`.
3. Optionally `nvidia-smi -lmc <min>,<max>`.
4. AC power + High Performance plan.
5. Re-run:
   `D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe object_rv2\common\benchmark_latency.py --results <yolov10s staging> --data D:\adas_rtx4060\int01w\datasets\bdd100k_det_yolo\data.yaml --out latency_yolov10s_FINAL.json`
6. Write `latency_status` stamp **FINAL** only if steps 2–5 succeed.

## Without admin
Keep NOT_FINAL / HARD_BLOCKED. Do not promote Heavy48/RIE benches to FINAL.
