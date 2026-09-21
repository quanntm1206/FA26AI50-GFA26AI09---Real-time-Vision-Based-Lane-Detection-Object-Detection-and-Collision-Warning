# Phân công Quân - Full pipeline, chuyên sâu Lane Detection

> Quân chạy toàn bộ pipeline, nghiên cứu sâu lane và chịu trách nhiệm shared contract/final integration. Detection, tracking và depth dùng frozen reference stack trong lane experiments.

## 1. Câu hỏi research

Trong cùng CULane protocol và runtime budget, Canny-Hough, UFLD, LaneATT, RESA và CLRNet khác nhau thế nào về F1, robustness theo scenario và khả năng xác định ego path? Cải tiến chỉ hợp lệ sau khi tái lập baseline và có ablation.

Reference stack ngoài lane: YOLOv10s + ByteTrack + Depth Anything V2 Metric Small + robust temporal TTC.

## 2. File được sửa và không được sửa

Được sửa: lane adapters/config experiment mới, integration scripts do Quân quản lý, notebook bổ sung và artifacts.

Không tự sửa thiếu đồng thuận:

- `contracts.py`, `pipeline.py`, contract v1, coordinates, units/null semantics.
- Official CULane lists, scenario mapping và evaluator formulas.
- Baseline configs/checkpoints đã dùng cho đối chứng.
- Detection/depth/TTC reference configs.

Contract change cần proposal, migration note, regression tests và rebuild cả ba bundle.

## 3. Dataset và environment

Đọc `DATASET_PATHS.md`. CULane giữ official train 88.880, val 9.675, test 34.680 và chín scenarios. Không random-resplit hoặc public redistribution.

```bash
conda env create -f envs/lane.yml
conda activate adas-lane-baselines
python -m pip install -e .
python -m pytest tests/lane tests/test_contracts.py tests/test_pipeline.py -q
jupyter lab notebooks/01_lane_baselines.ipynb
```

## 4. Model matrix và protocol

| Model | Vai trò | Training/benchmark |
|---|---|---|
| Canny-ROI-Hough | Classical sanity baseline | Không train; tune chỉ trên val |
| UFLD-R18 | Reference lane | Train/evaluate official CULane config |
| LaneATT | Anchor-based candidate | Train/evaluate official config |
| RESA | Spatial feature aggregation | Train/evaluate official config |
| CLRNet | Cross-layer refinement | Train/evaluate official config |

- Screening: toàn bộ năm baseline, một seed cho deep models.
- Confirmation: hai deep models tốt nhất, seeds 17/29/43.
- Báo CULane F1 tổng và từng scenario, FPS, p95 latency, VRAM, ego-path failure cases.
- Giữ resolution, timing scope, evaluator và split đúng protocol; khác biệt bắt buộc ghi trong limitations.

## 5. Paper và pinned repositories

| Model | Paper | Official repo | Revision đã chuẩn bị |
|---|---|---|---|
| UFLD | https://doi.org/10.1007/978-3-030-58586-0_17 | https://github.com/cfzd/Ultra-Fast-Lane-Detection | `353df107756b8c03c22c27201e33fc63d84ecfe6` |
| LaneATT | https://doi.org/10.1109/CVPR46437.2021.00036 | https://github.com/lucastabelini/LaneATT | `2f8583ba14eccba05e6779668bc3a38bc751984a` |
| RESA | https://doi.org/10.1609/AAAI.V35I4.16469 | https://github.com/ZJULearning/resa | `2d4e6312673eedd41ace54166686f4f2e70b50a3` |
| CLRNet | https://doi.org/10.1109/CVPR52688.2022.00097 | https://github.com/Turoad/CLRNet | `7269e9d1c1c650343b6c7febb8e764be538b1aed` |

Vẫn phải ghi checkpoint SHA-256, license và mọi environment patch trong run manifest.

## 6. Workflow

1. Chạy contract notebook và Canny fixture.
2. Xác minh CULane lists/evaluator và data root.
3. Smoke từng official repo riêng, không mở bốn integration cùng lúc.
4. Train/evaluate UFLD, LaneATT, RESA, CLRNet.
5. Confirmation top hai và cải tiến/ablation nếu còn thời gian.
6. Chuyển prediction sang `LaneEstimate`, kiểm tra ego-path cases.
7. Chạy full pipeline với frozen YOLOv10s/ByteTrack/depth/TTC.
8. Review artifacts của Triết/Khang và chuẩn bị final integration.

## 7. Definition of Done

- Năm lane baselines chạy cùng output contract và official evaluator.
- Có overall/per-scenario F1, latency, VRAM, raw evaluator output và failure gallery.
- Deep model run có exact repo revision, checkpoint hash, config, seed và TensorBoard.
- Full pipeline replay xuất JSONL/video không sửa tay.
- Cải tiến có baseline-vs-proposed ablation; baseline không bị ghi đè.
- Runtime cuối đo lại trên RTX 4060.

## 8. Lỗi thường gặp

- Resize ảnh nhưng không scale lane points đúng.
- Dùng segmentation metric thay CULane lane F1.
- So model khác resolution/timing scope.
- Tune trên test scenario.
- Lane F1 cao nhưng ego path sai; phải phân tích downstream.

## 9. Timeline cá nhân

Mốc freeze bắt buộc: **10/10/2026**.

- 15-20/09: contract/data/evaluator/Canny và reference pipeline.
- 21-27/09: bốn deep baseline screening.
- 28/09-03/10: confirmation, proposed ablation.
- 04-06/10: full pipeline và integration review.
- 07-10/10: report, clean rerun và group freeze.


