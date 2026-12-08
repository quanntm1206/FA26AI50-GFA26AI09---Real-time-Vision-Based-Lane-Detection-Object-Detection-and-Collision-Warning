# Phân công Khang - Full pipeline, chuyên sâu Metric Depth/TTC

> Khang's own repositories (Distance_TTC_v2, ADAS_Pipeline_v1) and what the app uses from them: [`IMPORTED_WORK.md`](IMPORTED_WORK.md).

> Khang chạy toàn bộ pipeline, nhưng nghiên cứu sâu depth error truyền xuống object distance, TTC và collision warning. Lane/detection/tracking dùng frozen reference stack.

## Bắt đầu từ đây

Nếu máy chưa setup hoặc đang lỗi CUDA/Jupyter/dependency, đọc và làm lần lượt `SETUP_ENVIRONMENT.md`. Không chạy nguyên official requirements của cả ba depth models trong cùng environment; RTX 5060 Ti dùng CUDA 12.8 và mỗi model có environment riêng.

Thứ tự tối thiểu: GPU/WSL gate → `adas-depth` → verify/merge hai data packages → shared depth tests → notebook smoke → Depth Anything V2 real-image smoke. Metric3D, UniDepth và CARLA chỉ bắt đầu sau khi các bước này pass.

## 1. Câu hỏi research

Depth model có metric tổng tốt nhất chưa chắc tạo TTC tốt nhất. Khang benchmark 3 depth models x 4 TTC methods, đo cả standalone depth và downstream warning.

Reference stack ngoài component chuyên sâu: UFLD-R18 + YOLOv10s + ByteTrack. Depth reference là Depth Anything V2 Metric Small; TTC reference là windowed linear regression/robust temporal config đã khóa.

## 2. File được sửa và không được sửa

Được sửa: depth model adapters/config experiment, TTC experiment implementations không phá contract, CARLA scenario scripts, notebook bổ sung và artifacts.

Không tự sửa:

- `contracts.py`, `pipeline.py`.
- Depth metric masks/formulas, metric-vs-relative units và resize/crop convention.
- TTC closing-speed sign, `null` semantics, risk levels.
- CARLA oracle/predicted separation và final test split.
- Frozen lane/detection/tracking configs.

Muốn thay protocol phải tạo config/version mới và regression tests; không ghi đè baseline.

## 3. Dataset và giới hạn hiện tại

Đọc `DATASET_PATHS.md` và `E:\Đồ án\data\README.md`.

- KITTI Depth: 1.000 labeled validation, 500 unlabeled test, **0 training pairs**.
- KITTI Object: project train/val 5.985/1.496 từ official labeled training IDs; official test 7.518 unlabeled.
- KITTI Tracking: images/calibration/labels dùng trajectory và TTC experiments.
- CCD: 2.880/720/900 video split, dùng risk stress-test, không phải metric-depth GT.

Trước 10/10, dùng official pretrained depth checkpoints. Không tuyên bố fine-tuning nếu training pairs chưa được bổ sung và kiểm định.

## 4. Experiment matrix

Depth models: Depth Anything V2 Metric Small, Metric3D, UniDepth.

TTC methods:

1. `finite_difference`: vận tốc từ hai quan sát cuối.
2. `linear_regression`: least-squares trên cửa sổ thời gian.
3. `theil_sen`: median pairwise slope, giảm ảnh hưởng outlier.
4. `kalman_constant_velocity`: lọc position/velocity theo constant-velocity state.

Chạy đủ 12 tổ hợp. Oracle depth/TTC chỉ là upper bound, lưu riêng khỏi predicted artifacts. Báo AbsRel, SqRel, RMSE, RMSE-log, delta1/2/3, object-distance MAE, TTC MAE/RMSE, warning precision/recall, FPS, p95 latency, VRAM và bootstrap confidence intervals.

## 5. Paper-based evidence

| Thành phần | Primary source | Official repo/checkpoint | Reproduced result |
|---|---|---|---|
| Depth Anything V2 | https://arxiv.org/abs/2406.09414 | Điền official revision/checkpoint/hash | Điền sau benchmark |
| Metric3D | https://doi.org/10.1109/ICCV51070.2023.00830 | Điền official revision/checkpoint/hash | Điền sau benchmark |
| UniDepth | https://doi.org/10.1109/CVPR52733.2024.00963 | Điền official revision/checkpoint/hash | Điền sau benchmark |
| Camera-only TTC | https://doi.org/10.1109/TITS.2018.2819827 | Protocol/config hash | Điền sau benchmark |

Với mỗi method, report nêu phương trình, window size, noise/filter parameters và tuning split.

## 6. Workflow

1. Chạy contract, depth metrics và TTC fixtures.
2. Xác minh KITTI Depth pairs/masks và data status.
3. Pin/smoke ba official depth models, giảm resolution trước khi đổi sang relative model.
4. Benchmark depth và object distance.
5. Tạo distance history theo `track_id`; xử lý ID switch/missing observation.
6. Chạy 12 depth-TTC combinations và bootstrap CI.
7. Chạy CCD stress-test và CARLA oracle/predicted smoke protocol.
8. Chạy full pipeline với frozen lane/detection/tracking.
9. Viết error propagation, ablation, failure cases và limitations.

## 7. Definition of Done

- Ba depth checkpoints có exact source/revision/license/hash và reproducible command.
- Đủ 12 tổ hợp depth-TTC hoặc có failure report rõ cho tổ hợp không chạy được.
- Metric/relative depth không bị trộn; không silently drop invalid pixels/samples.
- TTC không closing trả `null` và reason code đúng contract.
- Oracle/predicted artifacts tách biệt.
- Có bootstrap CI, timing/VRAM, failure gallery và full pipeline replay.
- Runtime cuối đo lại trên RTX 4060 laptop.

## 8. Lỗi thường gặp

- Đọc relative depth như mét hoặc sai camera intrinsics.
- Background trong bounding box làm object distance sai.
- ID switch tạo relative-speed spike.
- Dùng GT trong predicted mode.
- Tune threshold trên final test.
- Chỉ báo depth metric, bỏ qua TTC/warning downstream.

## 9. Timeline cá nhân

Mốc freeze bắt buộc: **10/10/2026**.

- 15-20/09: data/metrics/TTC smoke và reference pipeline.
- 21-27/09: ba depth model benchmarks.
- 28/09-03/10: 12 TTC combinations, bootstrap và ablation.
- 04-06/10: full pipeline, CCD/CARLA smoke và runtime.
- 07-10/10: report, clean rerun và handoff.


