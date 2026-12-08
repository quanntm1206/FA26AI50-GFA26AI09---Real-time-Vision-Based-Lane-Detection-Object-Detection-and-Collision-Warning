# Mục lục artifact

Sinh bằng `scripts/tidy/build_artifact_index.py` ngày 2026-10-30. Bản đầy đủ: `docs/artifacts_index.json`.

Nơi lưu: `git` là file trong repo; `local_d4` là `D:/FA26AI71_d4`; `local_quan` là `E:/FA26AI71_Quan/artifacts`.
Từ 2026-12-02 hai thư mục local này đã được chuyển lên Drive và xoá khỏi máy: `local_d4` → `ADAS/_archive/FA26AI71/D_drive/FA26AI71_d4/`,
`local_quan` → `ADAS/_archive/FA26AI71/artifacts/`. Tra từng thư mục trong [DRIVE_INDEX.md](DRIVE_INDEX.md).
Dữ liệu trên Drive: xem `DATA_LOCATIONS.md`. Ảnh dataset có license (BDD100K, CULane, CompCars, nuScenes, KITTI) không nằm trong git.

## Con số quan trọng

| Nội dung | Giá trị | File | Key | Nguồn |
|---|---|---|---|---|
| D1 BDD val mAP50, 10 lớp, imgsz 960 | 0.5849154459662146 | `local_d4:eval_d4/d1_bdd_val_same_settings.json` | `mAP50` | seed 17/29/43 nếu là trung bình; xem note trong file |
| D4-7c − D1, AP7 GT4 test fold A | 0.04080733383388696 | `local_d4:d5/gt4_table_v1.json` | `gt.gt4.A.D4_7c_minus_D1.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| D4-7c − D1, AP7 GT4 test fold B | 0.05295996712517059 | `local_d4:d5/gt4_table_v1.json` | `gt.gt4.B.D4_7c_minus_D1.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| AP7 D4-7c GT4 fold A | 0.48977140232376265 | `local_d4:d5/gt4_table_v1.json` | `gt.gt4.A.D4_7c.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| AP7 D4-7c GT4 fold B | 0.4891857469488109 | `local_d4:d5/gt4_table_v1.json` | `gt.gt4.B.D4_7c.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| AP5 D4-7c GT4 fold A, chỉ bỏ 2 class ở phép chấm | 0.49886718311495365 | `local_d4:d5/ap5_table_v1.json` | `b0_gt4.A.D4_7c.ap5.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| AP5 D4-7c GT4 fold B, chỉ bỏ 2 class ở phép chấm | 0.5034779340671532 | `local_d4:d5/ap5_table_v1.json` | `b0_gt4.B.D4_7c.ap5.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| TTC MAE giây, model base, KITTI | 0.9374428490040049 | `local_d4:w0/box_for_ttc_v2.json` | `models.base.ttc_mae_s` | seed 17/29/43 nếu là trung bình; xem note trong file |
| TTC MAE d1 − base, KITTI | 0.07002239396001897 | `local_d4:w0/box_for_ttc_v2.json` | `diff_vs_first.d1-base.ttc_mae_s.mean` | seed 17/29/43 nếu là trung bình; xem note trong file |
| Latency detector p95 ms, FP16 960, tiền xử lý + model + hậu xử lý | 5.6548310094513 | `local_d4:w4/bench_d1_960_fp16.json` | `total.p95` | seed 17/29/43 nếu là trung bình; xem note trong file |
| Latency detector p95 ms, FP16 1280, tiền xử lý + model + hậu xử lý | 7.560972968349233 | `local_d4:w4/bench_d1_1280_fp16.json` | `total.p95` | seed 17/29/43 nếu là trung bình; xem note trong file |

## Tổng số theo loại

| Loại | Số file | GB |
|---|---|---|
| Số liệu | 805 | 0.09 |
| Model | 350 | 40.48 |
| Hình báo cáo | 271 | 0.03 |
| Ảnh/video demo | 258 | 0.45 |
| Báo cáo, tài liệu | 126 | 0.45 |

## Số liệu

| Nơi lưu | Đường dẫn | MB | Ngày |
|---|---|---|---|
| git | `Phân chia/Integration_Triet_Khang/contracts/seg_result_v1.schema.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/contracts/tracking_metrics_v1.schema.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/docker/d4-train/jobs_w2.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/integration/env/gate_env.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/khang/env/gate_env.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolo11s_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolov10s_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolov8s_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/env/gate_env.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/latency/latency.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/segmentation/result_yolo11s-seg_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/segmentation/result_yolov8s-seg_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/vehicle_type/result_yolo11s-cls-car_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/vehicle_type/result_yolo11s-cls-truck_seed17.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_no_kitti_filtered/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_seg/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_sequences/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_sha/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_pass/tracking/tracking_metrics.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` | 3.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` | 1.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` | 4.6 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/b5_a73_latency_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_interleaved_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_v3.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/decision_int8_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/metrics_test_v2.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/gpu_clocks_summary.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_balanced.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_bestperf.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_tensorrt_fp16.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/gate_grid_dev_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town03_metrics_FT1r4_v1.json` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town07_metrics_FT1r4_v1.json` | 0.5 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/d1_ladder_results.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W240.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W320.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W480.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_heldout_W240.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/laptop_abab_gate_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_gate_v2.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pyspy_summary_bytetrack.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_test_result_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/validation_summary.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/vtype_decision.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/charts/d4_7c_decision.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/charts/d4_decision_2fold_v1.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/charts/final_table.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed29/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed29/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed43/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed43/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline2_yolov8s/yolov8s_seed17/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline2_yolov8s/yolov8s_seed29/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline2_yolov8s/yolov8s_seed29/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline2_yolov8s/yolov8s_seed43/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/baseline2_yolov8s/yolov8s_seed43/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s17/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s17/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s29/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s29/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s43/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s43/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s17_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s17_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s29_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s29_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s43_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d41_foldA/d41_foldA_s43_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s17_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s17_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s17_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s17_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s29_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s29_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s29_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s29_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s43_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s43_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s43_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldA/d4_foldA_s43_maskon/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s17_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s17_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s29_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s29_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s43_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4_foldB/d4_foldB_s43_maskon/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s17_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s17_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s29_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s29_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s43_maskoff/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4c_control_foldA/d4c_foldA_s43_maskoff/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s17_honly/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s17_honly/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s29_honly/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s29_honly/results.csv` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s43_honly/result.json` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/run_configs/d4h_honly_foldA/d4h_foldA_s43_honly/results.csv` | 0.0 | 2026-10-30 |
| git | `object_rv2/verification/result_yolo11n_seed17_smoke.json` | 0.0 | 2026-10-30 |
| git | `object_rv2/verification/result_yolov10n_seed17_smoke.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/goal_decision_ck_v1.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/goal_decision_cm_v1.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/goal_decision_co_v1.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/metrics_town05_v1_summary.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/metrics_v2_town05_fresh_summary.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/visual_gate_criteria_v1.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/visual_gate_v1.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/visual_gate_v4.json` | 0.0 | 2026-10-30 |
| git | `scripts/quan_near_wheel_20261002/visual_gate_v5.json` | 0.0 | 2026-10-30 |
| local_d4 | `d4_decision_2fold_v1.json` | 0.0 | 2026-10-22 |
| local_d4 | `d5/ap5_table_v1.json` | 0.0 | 2026-10-30 |
| local_d4 | `d5/gt4_table_v1.json` | 0.0 | 2026-10-28 |
| local_d4 | `d5/w3_thresholds_D1.json` | 0.0 | 2026-10-28 |
| local_d4 | `d5/w3_thresholds_D4_7c.json` | 0.0 | 2026-10-28 |
| local_d4 | `d5/w3b_thresholds_D1.json` | 0.0 | 2026-10-28 |
| local_d4 | `d5/w3b_thresholds_D4_7c.json` | 0.0 | 2026-10-28 |
| local_d4 | `eval_d4_final_B/d4_decision_v1.json` | 0.0 | 2026-10-21 |
| local_d4 | `pipeline_material/_pkg10/models/result_yolo11s-cls-car_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/models/result_yolo11s-cls-truck_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/models/result_yolov8s-seg_ft960_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/contracts/seg_result_v1.schema.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/contracts/tracking_metrics_v1.schema.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/integration/env/gate_env.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/khang/env/gate_env.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolo11s_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolov10s_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/detection/result_yolov8s_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/env/gate_env.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/latency/latency.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/segmentation/result_yolo11s-seg_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/segmentation/result_yolov8s-seg_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/vehicle_type/result_yolo11s-cls-car_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/example_pass/triet/vehicle_type/result_yolo11s-cls-truck_seed17.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_no_kitti_filtered/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_seg/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_sequences/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_fail_sha/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Integration_Triet_Khang/gates/fixtures/trk_v2_pass/tracking/tracking_metrics.json` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/object_rv2/verification/result_yolo11n_seed17_smoke.json` | 0.0 | 2026-10-28 |
| | còn 655 file, xem JSON | | |

## Model

| Nơi lưu | Đường dẫn | MB | Ngày |
|---|---|---|---|
| local_d4 | `d1_rfs_best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `pipeline_material/_old_d1_rfs_best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `pipeline_material/_pkg10/models/yolo11s-cls-car_best.pt` | 11.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/models/yolo11s-cls-truck_best.pt` | 11.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/models/yolov8s-seg_best.pt` | 23.9 | 2026-10-28 |
| local_d4 | `pipeline_material/object/d1_rfs_960.onnx` | 45.0 | 2026-10-28 |
| local_d4 | `pipeline_material/object/yolov8s_best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `pkg_7c/test/d4_7c_m2_friend/code/Phân chia/Integration_Triet_Khang/machine/exp/weights/yolo26n.pt` | 5.5 | 2026-10-27 |
| local_d4 | `pkg_7c/test/gdown_test/d1_rfs_best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `pkg_7c/test/work_m2/in/d1_rfs_best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `pkg_7c/test/work_m2/out/smoke_7c/weights/best.pt` | 22.5 | 2026-10-27 |
| local_d4 | `results_7c/m2_friend/d4_7c_foldB_s17_maskon/weights/best.pt` | 22.5 | 2026-10-27 |
| local_d4 | `results_7c/m2_friend/d4_7c_foldB_s29_maskon/weights/best.pt` | 22.5 | 2026-10-28 |
| local_d4 | `results_seeds/runs/yolov8s_seed29/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `results_seeds/runs/yolov8s_seed43/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `results_seeds/yolov10n_c3_rtx4060/yolov10n_seed29/best.pt` | 5.7 | 2026-10-24 |
| local_d4 | `results_seeds/yolov10n_c3_rtx4060/yolov10n_seed43/best.pt` | 5.7 | 2026-10-24 |
| local_d4 | `runs_7c/d4_7c_foldA_s17_maskon/weights/best.pt` | 22.5 | 2026-10-27 |
| local_d4 | `runs_7c/d4_7c_foldA_s29_maskon/weights/best.pt` | 22.5 | 2026-10-27 |
| local_d4 | `runs_7c/d4_7c_foldA_s43_maskon/weights/best.pt` | 22.5 | 2026-10-28 |
| local_d4 | `runs_7c/d4_7c_foldB_s43_maskon/weights/best.pt` | 22.5 | 2026-10-28 |
| local_d4 | `runs_7c/smoke_7c/weights/best.pt` | 22.5 | 2026-10-27 |
| local_d4 | `runs_d1seeds/d1_rfs_s29/weights/best.pt` | 22.5 | 2026-10-24 |
| local_d4 | `runs_d1seeds/d1_rfs_s43/weights/best.pt` | 22.5 | 2026-10-24 |
| local_d4 | `runs_d4c/d4c_foldA_s17_maskoff/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `runs_d4c/d4c_foldA_s29_maskoff/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `runs_d4c/d4c_foldA_s43_maskoff/weights/best.pt` | 22.5 | 2026-10-24 |
| local_d4 | `runs_foldA/d4_foldA_s17_maskoff/weights/best.pt` | 22.5 | 2026-10-21 |
| local_d4 | `runs_foldA/d4_foldA_s17_maskon/weights/best.pt` | 22.5 | 2026-10-20 |
| local_d4 | `runs_foldA/d4_foldA_s29_maskoff/weights/best.pt` | 22.5 | 2026-10-21 |
| local_d4 | `runs_foldA/d4_foldA_s29_maskon/weights/best.pt` | 22.5 | 2026-10-21 |
| local_d4 | `runs_foldA/d4_foldA_s43_maskoff/weights/best.pt` | 22.5 | 2026-10-21 |
| local_d4 | `runs_foldA/d4_foldA_s43_maskon/weights/best.pt` | 22.5 | 2026-10-21 |
| local_d4 | `runs_foldA_d41/d41_foldA_s17_maskon/weights/best.engine` | 25.6 | 2026-10-23 |
| local_d4 | `runs_foldA_d41/d41_foldA_s17_maskon/weights/best.fp16.onnx` | 22.6 | 2026-10-23 |
| local_d4 | `runs_foldA_d41/d41_foldA_s17_maskon/weights/best.onnx` | 45.0 | 2026-10-23 |
| local_d4 | `runs_foldA_d41/d41_foldA_s17_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldA_d41/d41_foldA_s29_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldA_d41/d41_foldA_s43_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldA_d4h/d4h_foldA_s17_honly/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `runs_foldA_d4h/d4h_foldA_s29_honly/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `runs_foldA_d4h/d4h_foldA_s43_honly/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `runs_foldB_friend/d4_foldB_s17_maskoff/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldB_friend/d4_foldB_s17_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldB_friend/d4_foldB_s29_maskoff/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldB_friend/d4_foldB_s29_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldB_friend/d4_foldB_s43_maskoff/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_foldB_friend/d4_foldB_s43_maskon/weights/best.pt` | 22.5 | 2026-10-22 |
| local_d4 | `runs_w2/w2_r1_foldA_s17/weights/best.pt` | 22.6 | 2026-10-29 |
| local_d4 | `runs_w2/w2_r1_foldA_s29/weights/best.pt` | 22.6 | 2026-10-29 |
| local_d4 | `runs_w2/w2_r1_foldA_s43/weights/best.pt` | 22.6 | 2026-10-29 |
| local_d4 | `runs_w2/w2_r1_foldB_s17/weights/best.pt` | 22.6 | 2026-10-30 |
| local_d4 | `runs_w2/w2_r1_foldB_s29/weights/best.pt` | 22.6 | 2026-10-30 |
| local_d4 | `runs_w2/w2_r1_foldB_s43/weights/best.pt` | 44.9 | 2026-10-30 |
| local_d4 | `taskC/smoke_d4c/weights/best.pt` | 22.5 | 2026-10-23 |
| local_d4 | `w4/d1_1280_fp16.engine` | 23.7 | 2026-10-28 |
| local_d4 | `w4/d1_1280_fp16.fp16.onnx` | 22.8 | 2026-10-28 |
| local_d4 | `w4/d1_1280_fp16.onnx` | 45.3 | 2026-10-28 |
| local_d4 | `w4/d1_640_fp16.engine` | 24.5 | 2026-10-28 |
| local_d4 | `w4/d1_640_fp16.fp16.onnx` | 22.5 | 2026-10-28 |
| local_d4 | `w4/d1_640_fp16.onnx` | 44.8 | 2026-10-28 |
| local_d4 | `w4/d1_800_fp16.engine` | 24.8 | 2026-10-28 |
| local_d4 | `w4/d1_800_fp16.fp16.onnx` | 22.5 | 2026-10-28 |
| local_d4 | `w4/d1_800_fp16.onnx` | 44.9 | 2026-10-28 |
| local_d4 | `w4/d1_960_fp16.engine` | 25.5 | 2026-10-28 |
| local_d4 | `w4/d1_960_fp16.fp16.onnx` | 22.6 | 2026-10-28 |
| local_d4 | `w4/d1_960_fp16.onnx` | 45.0 | 2026-10-28 |
| local_d4 | `w4/d1_960_int8.engine` | 25.2 | 2026-10-28 |
| local_d4 | `w4/d1_960_int8.int8.onnx` | 22.7 | 2026-10-28 |
| local_d4 | `w4/d1_960_int8.onnx` | 45.0 | 2026-10-28 |
| local_quan | `crash_eval_20261016/.fastembed_cache/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx/model.onnx` | 133.1 | 2026-10-17 |
| local_quan | `drive_upload_crash_v2/.fastembed_cache/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx/model.onnx` | 133.1 | 2026-10-17 |
| local_quan | `drive_upload_extra_20261017/.fastembed_cache/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx/model.onnx` | 133.1 | 2026-10-17 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/0.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/1.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/2.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/3.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/4.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/5.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/6.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/7.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/8.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260924_154047_lr_6e-04_b_16/ckpt/9.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260925_071103_lr_6e-04_b_16/ckpt/10.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260925_071115_lr_6e-04_b_16/ckpt/11.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260925_071124_lr_6e-04_b_16/ckpt/12.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260925_071132_lr_6e-04_b_16/ckpt/13.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed17/output/20260925_071141_lr_6e-04_b_16/ckpt/14.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_165144_lr_6e-04_b_16/ckpt/0.pth` | 141.6 | 2026-09-23 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/1.pth` | 141.6 | 2026-09-23 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/2.pth` | 141.6 | 2026-09-23 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/3.pth` | 141.6 | 2026-09-23 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/4.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/5.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260923_183842_lr_6e-04_b_16/ckpt/6.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_041604_lr_6e-04_b_16/ckpt/7.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_121107_lr_6e-04_b_16/ckpt/8.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_121107_lr_6e-04_b_16/ckpt/9.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_152551_lr_6e-04_b_16/ckpt/10.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_152601_lr_6e-04_b_16/ckpt/11.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_152609_lr_6e-04_b_16/ckpt/12.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_152619_lr_6e-04_b_16/ckpt/13.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed29/output/20260924_152629_lr_6e-04_b_16/ckpt/14.pth` | 141.6 | 2026-09-24 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/0.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/1.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/2.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/3.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/4.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/5.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/6.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/7.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/8.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_072020_lr_6e-04_b_16/ckpt/9.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_224629_lr_6e-04_b_16/ckpt/10.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_224643_lr_6e-04_b_16/ckpt/11.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_224651_lr_6e-04_b_16/ckpt/12.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_224659_lr_6e-04_b_16/ckpt/13.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_confirm_seed43/output/20260925_224708_lr_6e-04_b_16/ckpt/14.pth` | 141.6 | 2026-09-25 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260917_010243_lr_6e-04_b_24/ckpt/0.pth` | 141.6 | 2026-09-17 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260917_024826_lr_6e-04_b_24/ckpt/1.pth` | 141.6 | 2026-09-17 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260917_073829_lr_6e-04_b_24/ckpt/2.pth` | 141.6 | 2026-09-17 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260917_073829_lr_6e-04_b_24/ckpt/3.pth` | 141.6 | 2026-09-17 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260917_073829_lr_6e-04_b_24/ckpt/4.pth` | 141.6 | 2026-09-17 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_032656_lr_6e-04_b_24/ckpt/5.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_032656_lr_6e-04_b_24/ckpt/6.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/10.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/11.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/12.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/7.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/8.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_061505_lr_6e-04_b_16/ckpt/9.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260918_191529_lr_6e-04_b_16/ckpt/13.pth` | 141.6 | 2026-09-18 |
| local_quan | `experiments/clrnet_screen_seed17/output/20260922_080140_lr_6e-04_b_16/ckpt/14.pth` | 141.6 | 2026-09-22 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0001.pt` | 144.4 | 2026-09-25 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0002.pt` | 144.4 | 2026-09-25 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0003.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0004.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0005.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0006.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0007.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0008.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0009.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0010.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0011.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0012.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0013.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0014.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed29/output/experiments/laneatt_confirm_seed29/models/model_0015.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed43/output/experiments/laneatt_confirm_seed43/models/model_0001.pt` | 144.4 | 2026-09-26 |
| local_quan | `experiments/laneatt_confirm_seed43/output/experiments/laneatt_confirm_seed43/models/model_0002.pt` | 144.4 | 2026-09-26 |
| | còn 200 file, xem JSON | | |

## Hình báo cáo

| Nơi lưu | Đường dẫn | MB | Ngày |
|---|---|---|---|
| git | `Phân chia/Quân/evidence/figures/accuracy_latency_pareto.png` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/accuracy_latency_pareto.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/baseline_evidence_heatmap.png` | 0.1 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/baseline_evidence_heatmap.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/calibration_evidence_ladder.png` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/calibration_evidence_ladder.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/coverage_robustness.png` | 0.1 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/coverage_robustness.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/legal_evidence_funnel.png` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/legal_evidence_funnel.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/published_vs_local.png` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/published_vs_local.svg` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/reference_coverage.png` | 0.0 | 2026-10-30 |
| git | `Phân chia/Quân/evidence/figures/reference_coverage.svg` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png` | 0.8 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_violation_solid_left.jpg` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_phone_crossing_left.png` | 1.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/g5_parity_before_after.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/gates_g1_g4.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/per_session_counts.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/spawn_compare_v1_v2.jpg` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/depth_range_absrel.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/lane_culane_f1.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/object_bdd_map.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/phone_parity.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/a_architecture.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/b_flow.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c5_a_proto_arch.png` | 0.2 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c5_b_demo.png` | 0.4 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c5_c_val1.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c5_g_d4.png` | 0.4 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c5_h_phone_vs_pc.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/c_culane.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/d_bdd.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/e_kitti.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/f_a73.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/g_imbalance.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/h_lane_paper.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/i_lane_acclat.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/j_lane_scen.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/k_lane_method.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/l_carla.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/m_marking_real.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/n_marking_curves.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/o_det_map.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/p_det_curves.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/q_det_versions.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/r_trackers.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/s_latency_size.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/t_crash_closed_loop.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/t_depth.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/v_e2e.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/figures/x_fail03.png` | 0.4 | 2026-10-30 |
| git | `docs/reports/review2/charts/a73_class_dist.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/a73_class_dist_7c.png` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/charts/a73_versions_ci.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/a73_versions_ci_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/balance_before_after.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/carconf_tradeoff.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cleaning_flowchart.png` | 0.2 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D1.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D1_A.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D1_A_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4-7c_s17_A_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D41_s17.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D41_s29.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D41_s43.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s17_A.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s17_A_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s29_A.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s29_A_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s43_A.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/cm_D4_s43_A_7c.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/range_recall_kitti.png` | 0.1 | 2026-10-30 |
| git | `docs/reports/review2/charts/training_curves.png` | 0.1 | 2026-10-30 |
| git | `object_rv2/parallel_pipeline/fig_parallel_benchmark.png` | 0.1 | 2026-10-30 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/accuracy_latency_pareto.png` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/accuracy_latency_pareto.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/baseline_evidence_heatmap.png` | 0.1 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/baseline_evidence_heatmap.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/calibration_evidence_ladder.png` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/calibration_evidence_ladder.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/coverage_robustness.png` | 0.1 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/coverage_robustness.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/legal_evidence_funnel.png` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/legal_evidence_funnel.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/published_vs_local.png` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/published_vs_local.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/reference_coverage.png` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Quân/evidence/figures/reference_coverage.svg` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/object_rv2/parallel_pipeline/fig_parallel_benchmark.png` | 0.1 | 2026-10-28 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_082052_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_082052_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_084053_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_084053_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_090054_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_090054_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_092055_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_092055_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_094055_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_094055_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_100056_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_105903_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_105903_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_111903_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_111903_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_120654_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_120654_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_122655_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_122655_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_124656_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_124656_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_130656_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_130656_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_132657_ln_ratio_hist.png` | 0.0 | 2026-10-13 |
| local_quan | `calib/self_calib_v1_i2_vp1/plots/20261004_132657_width_vs_distance.png` | 0.0 | 2026-10-13 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f1_split_counts.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f2_lanes_per_image.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f3_slot_presence.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f4_test_scenarios.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f5_accuracy_latency.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f6_scenario_f1.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures/f7_canny_gallery.png` | 0.5 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f1_split_counts.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f2_lanes_per_image.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f3_slot_presence.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f4_test_scenarios.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f5_accuracy_latency.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f6_scenario_f1.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/figures_v2/f7_canny_gallery.png` | 0.5 | 2026-10-01 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f10_finetune_ablation.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f11_town05_strata.png` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f12_town05_failures.png` | 0.9 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f1_split_counts.png` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f2_lanes_per_image.png` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f3_slot_presence.png` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f4_test_scenarios.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f5_accuracy_latency.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f6_scenario_f1.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f7_canny_gallery.png` | 0.5 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f8_carla_screen.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/figures_v3/f9_finetune_curves.png` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/preview/f10_f11.jpg` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/preview/page-01.jpg` | 0.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/preview/page-02.jpg` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/preview/page-03.jpg` | 0.0 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/preview/page-04.jpg` | 0.0 | 2026-10-02 |
| | còn 121 file, xem JSON | | |

## Ảnh/video demo

| Nơi lưu | Đường dẫn | MB | Ngày |
|---|---|---|---|
| local_quan | `lane/a73_drive_20261004/consistency_v1/ttc_previews/event_01.mp4` | 0.2 | 2026-10-04 |
| local_quan | `lane/a73_drive_20261004/consistency_v1/ttc_previews/event_02.mp4` | 0.3 | 2026-10-04 |
| local_quan | `lane/a73_drive_20261004/review_pack_v1/ttc_context/event_01_context.mp4` | 6.9 | 2026-10-04 |
| local_quan | `lane/a73_drive_20261004/review_pack_v1/ttc_context/event_02_context.mp4` | 15.2 | 2026-10-04 |
| local_quan | `lane/clrnet/desktop_alpha_20260930_v1/lane_alpha.gif` | 4.7 | 2026-09-30 |
| local_quan | `lane/clrnet/desktop_alpha_20260930_v2/lane_alpha.gif` | 4.8 | 2026-09-30 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Extensions/ghbmnnjooekpmoecnnnilnnbdlolhkhi/1.110.1_0/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/aghbiahbpaijignceidepookljebhfak/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/agimnkijcaahngcdmfeangaknmldooml/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fhihpiojkbmbpdjeoajapmgkhlnakfjf/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/fmgjjmmmlfnkbppncabfkddbjimcfncm/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/kefjledonklijopmnomlcbpllchaibag/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/mpnpojknpmmopombnjdcgaaiekajbnjb/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/128.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/192.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/256.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/32.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/48.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/64.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/cdp_profile_20261001_0200/Default/Web Applications/Manifest Resources/pommaclcbfghclhalboakcipcmmndhcj/Trusted Icons/Icons/96.png` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/codec_probe_20261001_0210/VP80.webm` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/codec_probe_20261001_0210/mp4v.mp4` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/runs/0fe4938863dd47e6963a51bcd5de8e89/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/0fe4938863dd47e6963a51bcd5de8e89/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/567051dfcc1f466792a9c64d5d63fe27/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/567051dfcc1f466792a9c64d5d63fe27/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/6c8b088c16124bcc998d1c9bd902654d/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/6c8b088c16124bcc998d1c9bd902654d/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/73d2b4bffced402893038e2f239feeac/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/73d2b4bffced402893038e2f239feeac/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/7e71458c62284051abf402ab5f9a021d/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/80cbfeadf41f47d7a6c4ebc3a6e17803/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/81b2972dd5c042c0832abcb189eeb4d4/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/81b2972dd5c042c0832abcb189eeb4d4/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/8822dc39bbab4b6898fb00c3f3cf308d/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/bde78af2d1d34c4588ccdc55780ee4f9/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/d390bc17cf1b4c58a625e65076eeaf11/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/e088c8a249da42e880d9111f3dc51f7e/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/e088c8a249da42e880d9111f3dc51f7e/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/e9f5b84624eb483aadbd4e1f2df7573d/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/e9f5b84624eb483aadbd4e1f2df7573d/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/runs/eaf77cd7f6dd4e85a903dcafdaaf75b2/annotated.mp4` | 0.3 | 2026-10-01 |
| local_quan | `lane/demo/runs/eaf77cd7f6dd4e85a903dcafdaaf75b2/annotated.webm` | 0.8 | 2026-10-01 |
| local_quan | `lane/demo/smoke_carla_20261001_0145.mp4` | 0.6 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0150/desktop.png` | 0.4 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0150/mobile.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0150/mobile500.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0150/mobile500_final.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0200/desktop_error.png` | 0.2 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0200/desktop_idle.png` | 0.4 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0200/desktop_success.png` | 0.5 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0200/invalid.mp4` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0200/mobile390_idle.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0215/desktop_error.png` | 0.2 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0215/desktop_idle.png` | 0.4 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0215/desktop_success.png` | 0.5 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0215/invalid.mp4` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0215/mobile390_idle.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0225/desktop_error.png` | 0.2 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0225/desktop_idle.png` | 0.4 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0225/desktop_success.png` | 0.5 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0225/invalid.mp4` | 0.0 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0225/mobile390_idle.png` | 0.1 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0240/desktop_error.png` | 0.2 | 2026-10-01 |
| local_quan | `lane/demo/ui_review_20261001_0240/desktop_idle.png` | 0.4 | 2026-10-01 |
| | còn 108 file, xem JSON | | |

## Báo cáo, tài liệu

| Nơi lưu | Đường dẫn | MB | Ngày |
|---|---|---|---|
| git | `Phân chia/Khang/docs/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-30 |
| git | `Phân chia/Khang/docs/output-contract-v1.md` | 0.0 | 2026-10-30 |
| git | `Phân chia/Triết/docs/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-30 |
| git | `Phân chia/Triết/docs/output-contract-v1.md` | 0.0 | 2026-10-30 |
| git | `docs/assignments/assignment_khang_depth.md` | 0.0 | 2026-10-30 |
| git | `docs/assignments/assignment_quan_lane.md` | 0.0 | 2026-10-30 |
| git | `docs/assignments/assignment_triet_detection.md` | 0.0 | 2026-10-30 |
| git | `docs/assignments/group_integration_guide.md` | 0.0 | 2026-10-30 |
| git | `docs/assignments/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-30 |
| git | `docs/output-contract-v1.md` | 0.0 | 2026-10-30 |
| git | `docs/output-contract-v2.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/status/2026-10-02-lane-rv2-object-rv2-status.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx` | 0.8 | 2026-10-30 |
| git | `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf` | 0.7 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_FA26AI71.docx` | 5.7 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_FA26AI71.pdf` | 3.5 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/README.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/summary.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/summary.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/summary.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Review_Professor_20261016.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/task2/Task2_Review_Professor_round2_20261016.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/Object_Review2_FA26AI71.docx` | 0.4 | 2026-10-30 |
| git | `docs/reports/review2/Object_Review2_FA26AI71.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/Object_Review2_results_auto.docx` | 0.2 | 2026-10-30 |
| git | `docs/reports/review2/Object_Review2_results_auto.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/d4_7c_preregistration.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/README.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/repro/RUNS.md` | 0.0 | 2026-10-30 |
| git | `docs/reports/review2/w2_w3_preregistration.md` | 0.0 | 2026-10-30 |
| git | `docs/research/dataset_source_audit_2026-09-17.md` | 0.0 | 2026-10-30 |
| git | `docs/research/fly_brain_adas_feasibility_2026-09-28.md` | 0.0 | 2026-10-30 |
| git | `docs/research/fly_looming_v2_resolution_execution_plan_2026-09-29.md` | 0.0 | 2026-10-30 |
| git | `docs/research/vietnam_lane_legal_operations.md` | 0.0 | 2026-10-30 |
| git | `docs/research/vietnam_lane_legal_v2.md` | 0.0 | 2026-10-30 |
| git | `docs/research/vietnam_p121_acquisition_annotation_plan.md` | 0.0 | 2026-10-30 |
| local_d4 | `cleanup/CLEANUP_REPORT_20261030.md` | 0.0 | 2026-10-30 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Khang/docs/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Khang/docs/output-contract-v1.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Triết/docs/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/Phân chia/Triết/docs/output-contract-v1.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/assignments/assignment_khang_depth.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/assignments/assignment_quan_lane.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/assignments/assignment_triet_detection.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/assignments/group_integration_guide.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/assignments/integration_pipeline_selection_protocol.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/output-contract-v1.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/output-contract-v2.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/reports/status/2026-10-02-lane-rv2-object-rv2-status.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/reports/task2/Quan_Task2_Lane_Report_v2.docx` | 0.8 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf` | 0.7 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/dataset_source_audit_2026-09-17.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/fly_brain_adas_feasibility_2026-09-28.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/fly_looming_v2_resolution_execution_plan_2026-09-29.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/vietnam_lane_legal_operations.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/vietnam_lane_legal_v2.md` | 0.0 | 2026-10-28 |
| local_d4 | `pipeline_material/_pkg10/repo/docs/research/vietnam_p121_acquisition_annotation_plan.md` | 0.0 | 2026-10-28 |
| local_quan | `crash_eval_20261016/autopilot_M_report.md` | 0.0 | 2026-10-17 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p01a.html` | 2.1 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p02a.html` | 12.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p03a.html` | 9.6 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p04a.html` | 9.4 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p05a.html` | 6.6 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_1/a73_eval_review_p06a.html` | 7.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p01b.html` | 5.2 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p02b.html` | 8.3 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p03b.html` | 8.9 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p04b.html` | 5.0 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p05b.html` | 6.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/chia_2_nguoi/nguoi_2/a73_eval_review_p06b.html` | 6.0 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p01.html` | 17.2 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p02.html` | 21.1 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p03.html` | 18.4 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p04.html` | 14.4 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p05.html` | 13.3 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages/a73_eval_review_p06.html` | 13.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed/a73_eval_review_pmissed.html` | 8.0 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed_v2/a73_eval_review_pmissed.html` | 5.7 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed_v2/draw/a73_eval_review_pmissed.html` | 5.7 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed_v2/draw_v2/a73_eval_review_pmissed.html` | 5.7 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed_v2/draw_v3/a73_eval_review_pmissed.html` | 5.7 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_missed_v2/draw_v4/a73_eval_review_pmissed.html` | 5.7 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p01a.html` | 2.1 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p01b.html` | 5.2 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p02a.html` | 12.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p02b.html` | 8.3 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p02c.html` | 0.6 | 2026-10-20 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p03a.html` | 9.6 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p03b.html` | 8.9 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p04a.html` | 9.4 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p04b.html` | 5.0 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p05a.html` | 6.6 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p05b.html` | 6.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p06a.html` | 7.8 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/eval_review_v1/pages_split/a73_eval_review_p06b.html` | 6.0 | 2026-10-09 |
| local_quan | `lane/a73_drive_20261004/phase3_completion_report.md` | 0.0 | 2026-10-04 |
| local_quan | `lane/a73_drive_20261004/review_pack_v1/README.md` | 0.0 | 2026-10-04 |
| local_quan | `lane/a73_drive_20261004/review_pack_v2/a73_pool_review.html` | 59.1 | 2026-10-08 |
| local_quan | `lane/a73_drive_20261004/review_pack_v2/a73_pool_review_v2.html` | 17.6 | 2026-10-08 |
| local_quan | `lane/a73_drive_20261004/review_pack_v2/a73_pool_review_v2_layout1.html` | 17.5 | 2026-10-08 |
| local_quan | `lane/comparison/validation_review1/lane_evidence_matrix.md` | 0.0 | 2026-09-27 |
| local_quan | `lane/comparison/validation_review1/lane_model_comparison.md` | 0.0 | 2026-09-27 |
| local_quan | `lane/comparison/validation_review1/lane_selection_decision.md` | 0.0 | 2026-09-27 |
| local_quan | `lane/intrusion_next/fg_rv3_h3v2_a73_20261015/review_h3v2.html` | 0.0 | 2026-10-15 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/Quan_Task2_Lane_Report_v1.docx` | 0.8 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/Quan_Task2_Lane_Report_v1.pdf` | 0.7 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/Quan_Task2_Lane_Report_v2.docx` | 0.8 | 2026-10-01 |
| local_quan | `lane/task2_report/cb_task2_report_20261002/Quan_Task2_Lane_Report_v2.pdf` | 0.7 | 2026-10-01 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/Quan_Task2_Lane_Report_v3.docx` | 1.9 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/Quan_Task2_Lane_Report_v3.pdf` | 1.1 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/Quan_Task2_Lane_Report_v3.docx` | 1.9 | 2026-10-02 |
| local_quan | `lane/task2_report/cw_task2_report_20261002/draft1/Quan_Task2_Lane_Report_v3.pdf` | 1.1 | 2026-10-02 |
| local_quan | `lane/task2_report/db_task2_report_20261002/Quan_Task2_Lane_Report_v4.docx` | 3.0 | 2026-10-02 |
| local_quan | `lane/task2_report/db_task2_report_20261002/Quan_Task2_Lane_Report_v4.pdf` | 1.3 | 2026-10-02 |
| local_quan | `lane/task2_report/dw_task2_report_20261003/Quan_Task2_Lane_Report_v5.docx` | 3.0 | 2026-10-03 |
| local_quan | `lane/task2_report/dw_task2_report_20261003/Quan_Task2_Lane_Report_v5.pdf` | 1.4 | 2026-10-03 |
| local_quan | `lane/task2_report/eb_task2_report_20261003/Quan_Task2_Lane_Report_v6.docx` | 3.0 | 2026-10-03 |
| local_quan | `lane/task2_report/eb_task2_report_20261003/Quan_Task2_Lane_Report_v6.pdf` | 1.4 | 2026-10-03 |
| local_quan | `lane/task2_report/ed_task2_report_20261003/Quan_Task2_Lane_Report_v7.docx` | 3.0 | 2026-10-03 |
| local_quan | `lane/task2_report/ed_task2_report_20261003/Quan_Task2_Lane_Report_v7.pdf` | 1.4 | 2026-10-03 |
| local_quan | `og1_p3_chain/REPORT.md` | 0.0 | 2026-10-17 |
| local_quan | `validation_v1/report/summary.md` | 0.0 | 2026-10-14 |
| local_quan | `validation_v2/vehicle_type/decision/summary.md` | 0.0 | 2026-10-14 |

## Thư mục lớn (không liệt kê từng file)

| Nơi lưu | Thư mục | Số file | GB | Loại file chính |
|---|---|---|---|---|
| local_quan | `lane/intrusion_next` | 152552 | 22.40 | .txt 73512, .png 30168, .json 26079 |
| local_quan | `experiments/ufld_screen_seed17` | 79124 | 19.25 | .txt 79060, .pth 50, .json 7 |
| local_quan | `lane/intrusion_next/ba_wheel_semantic_continuous_20261001/development_full_v1/frames` | 5760 | 6.25 | .png 4320, .npz 1440 |
| local_quan | `lane/intrusion_next/au_wheel_center_calibration_20261001_1535/development_full_v1/frames` | 2880 | 4.93 | .png 2880 |
| local_quan | `lane/intrusion_next/r3_holdout_20260930_230601/capture/images` | 1800 | 4.03 | .png 1800 |
| local_quan | `lane/intrusion_next/bb_wheel_multiview_continuous_20261001/development_pilot_v2/frames` | 3840 | 3.62 | .png 3360, .npz 480 |
| local_quan | `experiments/laneatt_confirm_seed29` | 79085 | 3.59 | .txt 79049, .pt 15, .json 14 |
| local_quan | `experiments/laneatt_screen_seed17` | 79093 | 3.58 | .txt 79058, .pt 15, .json 13 |
| local_quan | `experiments/laneatt_confirm_seed43` | 79079 | 3.57 | .txt 79049, .pt 15, .json 11 |
| local_quan | `lane/intrusion_next/continuous_20260930_v2/images` | 1800 | 3.34 | .png 1800 |
| local_d4 | `d4_pack_v1` | 25453 | 2.86 | .txt 12726, .jpg 12725, .json 2 |
| local_quan | `lane/resa` | 44407 | 2.58 | .txt 44381, .pth 12, .json 10 |
| local_quan | `experiments/clrnet_screen_seed17` | 262342 | 2.54 | .txt 262133, .py 165, .pth 15 |
| local_d4 | `pkg_7c/test` | 682 | 2.42 | .py 288, .json 225, .md 32 |
| local_quan | `experiments/clrnet_confirm_seed29` | 54632 | 2.22 | .txt 54060, .py 478, (none) 18 |
| local_quan | `experiments/clrnet_confirm_seed43` | 44768 | 2.20 | .txt 44379, .py 319, .pth 15 |
| local_quan | `experiments/clrnet_confirm_seed17` | 44768 | 2.20 | .txt 44379, .py 319, .pth 15 |
| local_quan | `lane/intrusion_next/bb_wheel_multiview_continuous_20261001/development_pilot_v1/frames` | 2294 | 2.15 | .png 2007, .npz 287 |
| local_d4 | `pkg_7c/test/work_m2/data/d4_pack/images` | 9111 | 2.06 | .jpg 9111 |
| local_quan | `lane/carla_metric/carla_metric_20260930_town04_core_v1/ground_truth/images` | 990 | 2.00 | .png 990 |
| local_quan | `validation_v3/lane_events` | 3936 | 1.22 | .jpg 3853, .json 46, .gz 28 |
| local_quan | `lane/a73_drive_20261004` | 3787 | 1.06 | .jpg 2813, .png 652, .json 68 |
| local_quan | `lane/export` | 199 | 1.03 | .json 51, .jpg 40, .npy 40 |
| local_quan | `lane/carla_metric/carla_metric_20260930_town04_development_v2/ground_truth/images` | 378 | 0.70 | .png 378 |
| local_quan | `lane/intrusion_next/pilot_control_20260930_v1/images` | 300 | 0.51 | .png 300 |
| local_d4 | `w4` | 34 | 0.46 | .json 11, .onnx 10, .engine 5 |
| local_quan | `object/corridor_v1` | 51 | 0.43 | .jpg 22, .jsonl 14, .json 12 |
| local_quan | `risk/safe_gap_20261013` | 237 | 0.35 | .json 120, .jsonl 58, .png 20 |
| local_quan | `int01_final_rtx4060_20261016/20261015T171946Z_par_LaneTeach_20261004_084053_a73_30fps_4060_trt_r2` | 344 | 0.35 | .npy 335, .jsonl 6, .json 2 |
| local_quan | `int01_final_rtx4060_20261016/20261015T171829Z_par_LaneTeach_20261004_084053_a73_30fps_4060_trt_r1` | 327 | 0.33 | .npy 318, .jsonl 6, .json 2 |
| local_quan | `int01_final_rtx4060_20261016/20261015T172102Z_par_LaneTeach_20261004_084053_a73_30fps_4060_trt_r3` | 318 | 0.32 | .npy 309, .jsonl 6, .json 2 |
| local_quan | `lane/intrusion_next/ba_wheel_semantic_continuous_20261001/development_smoke_v2/frames` | 320 | 0.32 | .png 240, .npz 80 |
| local_quan | `lane/intrusion_next/ba_wheel_semantic_continuous_20261001/development_smoke_v1/frames` | 320 | 0.31 | .png 240, .npz 80 |
| local_quan | `int01_final_rtx4060_20261016/20261015T171614Z_par_LaneTeach_20261004_084053_a73_30fps_4060_pytorch` | 316 | 0.31 | .npy 307, .jsonl 6, .json 2 |
| local_quan | `lane/a73_drive_20261004/20261004_105903/frames` | 698 | 0.27 | .jpg 698 |
| local_quan | `crash_eval_20261016/.fastembed_cache` | 16 | 0.27 | (none) 6, .lock 5, .json 4 |
| local_quan | `drive_upload_crash_v2/.fastembed_cache` | 16 | 0.27 | (none) 6, .lock 5, .json 4 |
| local_quan | `drive_upload_extra_20261017/.fastembed_cache` | 16 | 0.27 | (none) 6, .lock 5, .json 4 |
| local_quan | `og1_p3_chain/.fastembed_cache` | 16 | 0.27 | (none) 6, .lock 5, .json 4 |
| local_quan | `lane/intrusion_next/au_wheel_center_calibration_20261001_1535/development_smoke_v1/frames` | 160 | 0.26 | .png 160 |
| local_quan | `lane/a73_drive_20261004/20261004_130656/frames` | 648 | 0.24 | .jpg 648 |
| local_quan | `lane/a73_drive_20261004/20261004_100056/frames` | 702 | 0.24 | .jpg 702 |
| local_quan | `lane/a73_drive_20261004/20261004_111903/frames` | 648 | 0.24 | .jpg 648 |
| local_d4 | `d5/sheets_v1` | 111 | 0.24 | .png 110, .json 1 |
| local_quan | `lane/demo` | 1501 | 0.23 | (none) 858, .json 195, .png 124 |
| local_quan | `lane/a73_drive_20261004/20261004_120654/frames` | 606 | 0.22 | .jpg 606 |
| local_d4 | `anon_h` | 602 | 0.22 | .jpg 600, .jsonl 1, .json 1 |
| local_quan | `lane/a73_drive_20261004/20261004_122655/frames` | 629 | 0.21 | .jpg 629 |
| local_quan | `lane/lstr` | 44382 | 0.21 | .txt 44367, .json 11, .pkl 3 |
| local_quan | `lane/a73_drive_20261004/20261004_094055/frames` | 632 | 0.21 | .jpg 632 |
| local_quan | `lane/a73_drive_20261004/20261004_090054/frames` | 624 | 0.20 | .jpg 624 |
| local_quan | `lane/a73_drive_20261004/20261004_132657/frames` | 477 | 0.19 | .jpg 477 |
| local_quan | `lane/a73_drive_20261004/20261004_082052/frames` | 657 | 0.18 | .jpg 657 |
| local_quan | `lane/a73_drive_20261004/20261004_092055/frames` | 600 | 0.18 | .jpg 600 |
| local_quan | `lane/onnx_validation` | 38716 | 0.18 | .txt 38708, .log 4, .json 4 |
| local_d4 | `.` | 15 | 0.17 | .log 6, .json 3, .md 2 |
| local_d4 | `w0/outputs` | 2144 | 0.17 | .gz 1340, .json 536, .log 268 |
| local_quan | `lane/a73_drive_20261004/20261004_084053/frames` | 609 | 0.16 | .jpg 609 |
| local_quan | `lane/a73_drive_20261004/20261004_124656/frames` | 620 | 0.16 | .jpg 620 |
| local_d4 | `runs_foldA_d41/d41_foldA_s17_maskon` | 32 | 0.15 | .jpg 13, .png 7, .json 3 |
| local_d4 | `w0/runs` | 1340 | 0.15 | .gz 1340 |
| local_quan | `validation_v1/lane` | 129810 | 0.13 | .txt 129798, .json 4, .png 4 |
| local_quan | `lane/intrusion_next/pilot_smoke_20260930_v1/images` | 75 | 0.13 | .png 75 |
| local_quan | `lane/carla_metric` | 7035 | 0.13 | .json 7021, .log 14 |
| local_d4 | `eval_d4/pages` | 3 | 0.12 | .html 2, .jsonl 1 |
| local_d4 | `results_7c/m2_friend` | 56 | 0.12 | .jpg 26, .png 14, .yaml 4 |
| local_d4 | `results_seeds/runs` | 48 | 0.11 | .jpg 26, .png 14, .pt 4 |
| local_quan | `orchestration/lane_confirmation_20260923` | 43 | 0.10 | .log 24, .json 6, .sh 4 |
| local_d4 | `runs_w2/w2_r1_foldB_s43` | 13 | 0.10 | .jpg 7, .yaml 2, .pt 2 |
| local_quan | `og1_p3_chain/logs` | 10 | 0.10 | .log 8, .pid 1, .sh 1 |
| local_d4 | `scripts` | 55 | 0.09 | .py 21, .sh 18, .md 6 |
| local_d4 | `pipeline_material/_pkg10` | 1351 | 0.07 | .py 664, .json 247, .log 99 |
| local_quan | `validation_v2/ufld` | 92902 | 0.07 | .txt 92870, .json 15, .md 8 |
| local_d4 | `pipeline_material/object` | 4 | 0.07 | .json 2, .onnx 1, .pt 1 |
| local_d4 | `eval_d4_c025/pages` | 3 | 0.07 | .html 2, .jsonl 1 |
| local_d4 | `w0/kitti_preds` | 4 | 0.06 | .json 4 |
| local_d4 | `runs_foldA/d4_foldA_s17_maskon` | 28 | 0.06 | .jpg 13, .png 7, .yaml 2 |
| local_d4 | `runs_foldA/d4_foldA_s17_maskoff` | 28 | 0.06 | .jpg 13, .png 7, .yaml 2 |
| local_d4 | `runs_foldA_d41/d41_foldA_s29_maskon` | 28 | 0.06 | .jpg 13, .png 7, .yaml 2 |
| local_d4 | `runs_foldA_d41/d41_foldA_s43_maskon` | 28 | 0.06 | .jpg 13, .png 7, .yaml 2 |
