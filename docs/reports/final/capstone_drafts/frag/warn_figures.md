# warn figures and tables (ch4b_warning.md and appendix_amendments.md)

Charts are written by the chart writer; the warn writer only references `charts/<name>.png` and specifies the data. All data are read from the sources listed. No dataset or A73 images are used.

## Figures

| id | caption | file | data source | chart script needed |
|---|---|---|---|---|
| Fig. 4.B1 | Amendment timeline: the 75 keys of the warning protocol by date and recorded verdict | charts/fig_amendment_timeline.png | `charts/data_amendments.csv` (exists), columns `key, number, date, verdict, default_change`. Draw one marker per row: x = `date`, y = `number` (or a strip chart in key order), colour = `verdict` (PASS, FAIL, NOT PASS, descriptive, no verdict recorded, no result, withdrawn, absent). Mark rows whose `default_change` states a default change (26, 59 and the app-default rows). The row with `verdict` = absent (number 40) must be drawn as a gap; note that `amendment_39` has no parent key | yes |
| Fig. 4.B2 | Amendment 68: each arm as invalid onsets removed against valid threats lost, with the score = 0 line | charts/fig_arms_tradeoff.png | Table 4.B6 of ch4b: `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.pessimistic_level1` and `.optimistic_level1`, or the CSV `E:/wt_app_test/docs/reports/app/s12_v68_assets/a68_arms.csv`. Columns to plot: `arm`, `removed_pess`, `removed_opt`, `lost` (valid threats lost, 87 threats in total), line removed = 10 x lost (score 0). Arms: H1m, H1s, R13, R14, R15, R16, RE, RC | yes (a68_arms_tradeoff.png in s12_v68_assets is the project version; redraw in the shared style) |
| Fig. 4.B3 | Median audible lead time of the oracle, the oracle with perception (R1) and the app (R0), against the NHTSA lines | charts/fig_ncap_ladder.png | `app_fps_protocol_v1.json#amendment_72.result.pooled_median_lead_s` (keys R2_aud 1.0, R1_aud 0.0, R0_aud 0.0 and the level-1 keys R2_l1, R1_l1, R0_l1) and `#amendment_72.result.by_class`; NHTSA lines LVS 2.1, LVM 2.0, LVD 2.4 s and medians of GT TTC at the audible onset 1.07 / 1.01 / 0.88 s from `#amendment_71.result.audible` and `#amendment_71.source`. Columns: `label, value_s, kind` (kind = oracle / perception / app / nhtsa_line / measured_gt_ttc) | yes |
| Fig. 4.B4 | Closed-loop collision avoidance in CARLA: avoidance rate with lower bound, and false warnings per 10 minutes with the gate line at 1.0 | charts/fig_carla_closed_loop.png | `charts/data_carla.csv` (written by `charts/make_data_carla.py`), columns `variant, n, avoided, rate, cp_lower, fa_per_10min, ci_low, ci_high, src`. Left panel: rows with `n` filled (rate, error bar to `cp_lower`). Right panel: rows with `fa_per_10min` filled with `ci_low`..`ci_high` and a horizontal line at 1.0. Hatch the R30 rows and label "post hoc"; the tune / hold-out rows are not independent. `cp_lower` of the v1 rows and of the 34 / 34 row is computed (Clopper-Pearson, formula in the script header) | yes |

## Tables

| id | content | source |
|---|---|---|
| Table 4.B1 | KITTI false-warning candidates (amendments 17-35) | app_fps_protocol_v1.json, keys as tagged per row |
| Table 4.B2 | A73 suppressors and gates (amendments 41-48) | same |
| Table 4.B3 | Onset gates S9-S16 and S12 (amendments 49-63) | same |
| Table 4.B4 | S12 against S0, `stats_plan_v1` | app_fps_protocol_v1.json#stats_plan_v1.result |
| Table 4.B5 | CARLA with real lane models (amendments 54, 56, 57) | app_fps_protocol_v1.json#amendment_54 / 56 / 57 |
| Table 4.B6 | Amendment 68 arms | app_fps_protocol_v1.json#amendment_68.result_offline |
| Table 4.B7 | Imminent tier gates (amendment 64) | app_fps_protocol_v1.json#amendment_64.result |
| Table 4.B8 | CARLA collisions, app pipeline (amendment 65) | app_fps_protocol_v1.json#amendment_65.result_pc / result_phone |
| Table 4.B9 | NHTSA NCAP scenarios (amendment 71) | app_fps_protocol_v1.json#amendment_71.result |
| Table 4.B10 | Oracle ladder (amendment 72) | app_fps_protocol_v1.json#amendment_72.result |
| Table 4.B11 | ETTC (amendment 66a) | app_fps_protocol_v1.json#amendment_66.result |
| Table 4.B12 | CAMP (amendment 67) | app_fps_protocol_v1.json#amendment_67.result |
| Table 4.B13 | New signals (amendment 69) | app_fps_protocol_v1.json#amendment_69 |
| Table 4.B14 | Tailgating tier (amendment 70) | app_fps_protocol_v1.json#amendment_70.result |
| Table 4.B15 | Rider prior (amendment 73) | app_fps_protocol_v1.json#amendment_73.result |
| Table 4.B16 | Phone runtime OURS and NAIVE | E:/week_runs/a74/runtime_74.json |
| Table 4.B17 | Phone warning scores (placeholders, pending) | expected E:/week_runs/a74/compare_score.json (scripts/phone/compare_score.py) |
| Table 4.B18 | Closed-loop CARLA, v1 and v2.1 | E:/FA26AI71_Quan/artifacts/crash_eval_20261016/{crash_summary_v2.json,score3_test_highway_b1.0.json}; G:/My Drive/ADAS/results/crash_v21_20261019/{summaries,mix} |
| Appendix A table | Amendment register, keys 1-75 | appendix_amendments.md (index of this part); raw text in app_fps_protocol_v1.json; verdict categories in charts/data_amendments.csv |
