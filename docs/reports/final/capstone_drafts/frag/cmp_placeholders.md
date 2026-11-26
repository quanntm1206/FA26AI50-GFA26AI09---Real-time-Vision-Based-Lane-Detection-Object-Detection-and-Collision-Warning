# cmp placeholders (ch4c_comparison_a75.md)

| Placeholder | What | Producing script | Expected file |
|---|---|---|---|
| {{BENCH_VCA_YOLOV10N_ORT_CPU_MS_P50_P1}} and the P95 / P2 variants | On-device ORT CPU latency, pass 1 or 2 | phone benchmark activity; summary needs a script or bench_runtime.py output | E:/week_runs/a75/phone_bench/bench_raw/vca_yolov10n_p1.json, _p2.json |
| {{BENCH_SDI_YOLOX_NANO_ORT_CPU_MS_P50_P1}} and variants | Same for YOLOX-nano | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_yolox_nano_p1.json, _p2.json |
| {{BENCH_SDI_UFLD_CULANE_ORT_CPU_MS_P50_P1}} and variants | Same for UFLD CULane | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_ufld_culane_p1.json, _p2.json |
| {{BENCH_SDI_LDRN_DEPTH_ORT_CPU_MS_P50_P1}} and variants | Same for LapDepth | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_ldrn_depth_p1.json, _p2.json |
| {{BENCH_<MODEL>_PC_GPU_MS_P50}}, {{BENCH_<MODEL>_PC_GPU_MS_P95}} | PC GPU latency of each system's models | E:/wt_app_test/scripts/ext75/bench_runtime.py | E:/week_runs/a75/runtime.json |
| {{MISSING: licence of OP, FP; commit of OP, FP, open-adas, OURS build}} | System table | none (owner or third-party clone needed) | F:/ext75/COMMITS.txt |
| {{MISSING: IEEE reference entries for comma2k19, openpilot, IVBSS}} | Reference list | none | references.md |
