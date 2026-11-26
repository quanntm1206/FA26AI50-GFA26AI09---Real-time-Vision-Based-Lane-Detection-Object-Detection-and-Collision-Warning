# cmp placeholders (ch4c_comparison_a75.md)

| Placeholder | What | Producing script | Expected file |
|---|---|---|---|
| {{BENCH_<MODEL>_PC_GPU_MS_P50}}, {{BENCH_<MODEL>_PC_GPU_MS_P95}} | PC GPU latency of each system's models | E:/wt_app_test/scripts/ext75/bench_runtime.py | E:/week_runs/a75/runtime.json |
| {{MISSING: build hash of the OURS phone runs; commit of flowpilot clone; commit of open-adas clone}} | System table | none (owner machine: `git -C <clone> rev-parse HEAD`) | F:/ext75, E:/ext/flowpilot, E:/ext/openpilot |
