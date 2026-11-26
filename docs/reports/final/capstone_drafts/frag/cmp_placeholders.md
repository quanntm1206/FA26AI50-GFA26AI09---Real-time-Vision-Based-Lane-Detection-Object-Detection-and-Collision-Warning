# cmp placeholders (ch4c_comparison_a75.md)

| Placeholder | What | Producing script | Expected file |
|---|---|---|---|
| {{A73_<SYS>_FALSE_PER_H_PESS}} | False level >= 1 per hour, unlabelled counted invalid; SYS in OURS, OP, FP, LYNE, VCA, SDI, LYNE_A, VCA_A, OADAS_A and LYNE_PHONE (the last is an extension, not in the brief list) | E:/wt_app_test/scripts/ext75/score_all.py | E:/week_runs/a75/score.json |
| {{A73_<SYS>_FALSE_PER_H_OPT}} | Same, unlabelled counted neutral | score_all.py | E:/week_runs/a75/score.json |
| {{A73_<SYS>_FALSE_PER_H_EST}} | Same, ratio estimate (75b) | score_all.py | E:/week_runs/a75/score.json |
| {{A73_<SYS>_NUISANCE_PER_H}} | Nuisance-flagged onsets per hour (75d) | score_all.py | E:/week_runs/a75/score.json |
| {{A73_<SYS>_PPV_STRICT}} | Strict PPV (75d) | score_all.py | E:/week_runs/a75/score.json |
| {{CARLA_<SYS>_LEAD_TIME_MEDIAN}}, {{CARLA_<SYS>_NHTSA_PASS}} | CARLA warning lead time and NHTSA pass per trial (names proposed by cmp, not in the brief) | score_all.py | E:/week_runs/a75/score.json |
| {{BENCH_VCA_YOLOV10N_ORT_CPU_MS_P50_P1}} and the P95 / P2 variants | On-device ORT CPU latency, pass 1 or 2 | phone benchmark activity; summary needs a script or bench_runtime.py output | E:/week_runs/a75/phone_bench/bench_raw/vca_yolov10n_p1.json, _p2.json |
| {{BENCH_SDI_YOLOX_NANO_ORT_CPU_MS_P50_P1}} and variants | Same for YOLOX-nano | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_yolox_nano_p1.json, _p2.json |
| {{BENCH_SDI_UFLD_CULANE_ORT_CPU_MS_P50_P1}} and variants | Same for UFLD CULane | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_ufld_culane_p1.json, _p2.json |
| {{BENCH_SDI_LDRN_DEPTH_ORT_CPU_MS_P50_P1}} and variants | Same for LapDepth | same | E:/week_runs/a75/phone_bench/bench_raw/sdi_ldrn_depth_p1.json, _p2.json |
| {{BENCH_<MODEL>_PC_GPU_MS_P50}}, {{BENCH_<MODEL>_PC_GPU_MS_P95}} | PC GPU latency of each system's models | E:/wt_app_test/scripts/ext75/bench_runtime.py | E:/week_runs/a75/runtime.json |
| {{MISSING: licence of OP, FP; commit of OP, FP, open-adas, OURS build}} | System table | none (owner or third-party clone needed) | F:/ext75/COMMITS.txt |
| {{MISSING: final E:/week_runs/a75/score.json}} | Source of Table 6 | score_all.py | E:/week_runs/a75/score.json |
| {{MISSING: IEEE reference entries for comma2k19, openpilot, IVBSS}} | Reference list | none | references.md |
