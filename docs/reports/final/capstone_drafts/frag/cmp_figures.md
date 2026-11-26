# cmp figures and tables (ch4c_comparison_a75.md)

| Id | Caption | Data source file | Chart script needed |
|---|---|---|---|
| Table 1 | Level 1, comma2k19, radar label, 9 systems | E:/week_runs/a75/<SYS>_c2k_score.json (level1); copy in charts/data_c2k.csv | no |
| Table 2 | Level 2, comma2k19, radar label | same (level2) | no |
| Table 3 | Lead range against radar | same (lead_range_vs_radar) | no |
| Table 4 | KITTI replay, 7 systems | E:/week_runs/a75/<SYS>/kitti_score.json (variants[*].metrics) | no |
| Table 5 | Phone runtime: OURS, NAIVE, LYNE_PHONE | E:/week_runs/a74/runtime_74.json, E:/week_runs/a75/LYNE_PHONE_runtime.json; copy in charts/data_phone_runtime.csv | no |
| Table 6 | A73 owner-label metrics (placeholders) | E:/week_runs/a75/score.json (pending) | no |
| Table 7 | On-device model latency (placeholders) | E:/week_runs/a75/phone_bench/bench_raw/*.json (summary pending) | no |
| Figure 1 | False onsets per hour on comma2k19, level 1 and level 2, by system and tier, with exact Poisson 95 % intervals as error bars | charts/data_c2k.csv (columns system, tier, level, false_per_h, ci_low, ci_high, ppv, onsets, exposure_h, src) | yes: `charts/fig_c2k_false_per_h.png`. Spec: two panels (level 1, level 2) with the system order OP, FP, OURS_PC, LYNE, VCA, SDI, LYNE_A, VCA_A, OADAS_A; bars = false_per_h, whiskers = ci_low to ci_high; colour by tier (B or A); log y axis because VCA_A is above 100 per hour (use a symlog axis so the 0.0 of OP is drawn); annotate onsets n above each bar; no "better" wording in the title |
| Figure 2 | Phone runtime of OURS_PHONE, NAIVE_PHONE and LYNE_PHONE: mean FPS, lowest-run FPS, p95 frame time | charts/data_phone_runtime.csv (columns system, fps_mean, fps_min, p95_ms, src) | yes: `charts/fig_phone_runtime.png`. Spec: two panels; left grouped bars of fps_mean with a marker for fps_min; right bars of p95_ms; the caption must say that p95_ms is the total frame time for OURS and NAIVE and Lyne's own frame latency for LYNE_PHONE (not like for like) |

Both CSV files were written by `C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/d1df3c4a-d459-42cd-bf26-dac430105c45/scratchpad/cmp/mkcharts.py` from the score files (read only). Figure 1 shows the numbers of Tables 1 and 2; Figure 2 shows the numbers of Table 5.
