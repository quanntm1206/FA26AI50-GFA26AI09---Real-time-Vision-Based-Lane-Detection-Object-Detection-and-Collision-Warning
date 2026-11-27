# Appendix B. Traceability of numbers

Every number of the body comes from a file of the repository (first table) or from a file kept outside it (second table). The sha256 is the one recorded in `docs/reports/final_RP_data/MANIFEST.json` when the file was copied there, or computed from the working copy.

Table B.1. Which repository files carry the numbers?

| Source file | Used in | sha256 (first 16) |
|---|---|---|
| `docs/reports/app/app_fps_protocol_v1.json` | ch4c | 4906a5ceb69388d2 |
| `apps/android/app/src/proto/assets/depth_ttc_v1.json` | ch3 | 2cecff96f00bae82 |
| `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertTiers.kt` | ch3 | 57c39455da900a90 |
| `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt` | ch3, ch4b | 8c327fbc48a2bed3 |
| `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt` | ch3 | 54cb87b5daf5fb45 |
| `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S12Gate.kt` | ch3 | 98531c60d75e778d |
| `docs/reports/app/app_fps_protocol_v1.json` | appendix, ch2, ch3, ch4a, ch4b, ch5 | 4906a5ceb69388d2 |
| `docs/reports/app/app_fps_v1.json` | ch5 | 4ab47f554c91dedb |
| `docs/reports/app/app_fps_v1.md` | ch5 | 37c092d4fce5247a |
| `docs/reports/app/carla_radar_tradeoff_v53.md` | ch4b | f1f1ed14ebf2e0a6 |
| `docs/reports/app/fcw_false_warning_v37.md` | ch2, ch4b | b6c7f5e4752e69c8 |
| `docs/reports/app/final_kpi_v1.md` | ch4a, ch5 | 568123458d421c20 |
| `docs/reports/app/kitti_replay_v1.json` | ch4a | e89cdf20de9754d6 |
| `docs/reports/app/lane_stability_methods.md` | ch3 | 3dc486fe4b6bc668 |
| `docs/reports/app/pc_phone_ladder_v27.md` | ch5 | cb98659a56a1b39d |
| `docs/reports/app/phone_gap_attribution_v28.md` | ch3, ch4b, ch5 | f8f554334b3859a1 |
| `docs/reports/app/range_ttc_v13.md` | ch4a | 2a1f43c22261f2e4 |
| `docs/reports/app/research_framing_v1.md` | ch3 | 3a6035b6dc869f02 |
| `docs/reports/app/thermal_fps_v18.md` | ch5 | eed253b0b417e902 |
| `docs/reports/e5/E5_report.md` | ch5 | cd9b11e3f5bffcb1 |
| `docs/reports/final/capstone_drafts/charts/data_carla.csv` | ch4b | e49275fafc84a840 |
| `docs/reports/final/capstone_drafts/charts/data_ladder.csv` | ch4a | 9ffa377c7bf2d2ce |
| `docs/reports/final/capstone_drafts/frag/base_figures.md` | ch4a | 58c47543fb9921a9 |
| `docs/reports/final_RP_data/a74_runtime/runtime_74.json` | ch5 | 55f44f567795287e |
| `docs/reports/final_RP_data/a75_labels/agreement_75f.json` | ch3, ch4b, ch4c | 75b9e1f9c1305648 |
| `docs/reports/final_RP_data/a75_scores/LYNE_PHONE_runtime.json` | ch5 | d654690e68bd462b |
| `docs/reports/final_RP_data/a75_scores/OURS_PC_c2k_score.json` | ch4c | ca9838e22495ac8c |
| `docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json` | ch4c | dacba3a9e979c0bf |
| `docs/reports/final_RP_data/a76_scores/score_a76b.json` | ch4c | a4c554250d19bd92 |
| `docs/reports/object/FA26AI71_Object_Report.md` | ch2, ch3, ch4a | 9a18455b8f755034 |
| `docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json` | ch4a | 6e74afb199f56f5c |
| `scripts/ext75/c2k_score.py` | ch4c | b8fc5cec604f1d7e |
| `scripts/ext75/run_tierb.py` | ch4c | 648b20570d2b976d |

Table B.2. Which sources lie outside the repository?

| Source | Used in |
|---|---|
| `GitHub origin/ttc/dev-oxs-v13-20261121 commit 856e08c8, results/v13/tables.md and results/v12/best_vs_paper.md` | ch4a |
| `offrepo:ResearchVault/2026-11-04-e5-phone-students` | ch5 |
| `offrepo:ResearchVault/experiments/2026-10-16-int8-clrnet-a73-on-device` | ch5 |
| `offrepo:ResearchVault/incidents/2026-10-14-yolov8-int8-head-quantisation` | ch5 |
| `offrepo:ResearchVault/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse` | ch5 |
| `offrepo:crash_protocol_v2.json` | ch4b |
| `offrepo:cv21d_summary.json` | ch4b |
| `offrepo:depth_v12_compare` | ch4a |
| `offrepo:gt4_table_v1` | ch4a |
| `offrepo:p1_fa_holdout_E4R30.json` | ch4b |
| `offrepo:report_1117` | ch3, ch4a |
