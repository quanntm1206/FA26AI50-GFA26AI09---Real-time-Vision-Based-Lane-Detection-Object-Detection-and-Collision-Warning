# Phân công Triết - Full pipeline, chuyên sâu Detection/Tracking

> **Bắt đầu tại đây.** Triết chạy toàn bộ pipeline nhưng chỉ train/tuning YOLOv10 và ByteTrack. Lane, depth và TTC dùng frozen reference stack.

## 1. Thành quả cuối cần bàn giao

Một pipeline nhận video/image và xuất lane overlay, tracked objects, metric depth, TTC/risk, JSONL và demo video. Phần research trả lời: trong cùng dữ liệu và training budget, YOLOv10n/s/m tạo trade-off accuracy-runtime và tracking stability như thế nào?

Reference stack ngoài component chuyên sâu:

- Lane: UFLD-R18 frozen checkpoint.
- Depth: Depth Anything V2 Metric Small frozen checkpoint.
- TTC: robust temporal TTC frozen config.
- Detector đối chứng trung tâm: YOLOv10s; tracking: ByteTrack.

## 2. File được sửa và không được sửa

Được sửa: adapter/config experiment mới trong `detection/`, notebook cell bổ sung, training scripts và artifacts của Triết.

Không tự sửa:

- `src/adas_baselines/contracts.py`, `pipeline.py`.
- `detection/bdd100k.py`, BDD class order, split hoặc coordinate conversion.
- Fairness rules trong `detection/config.py` và baseline configs.
- Lane/depth/TTC reference implementation/config.

Muốn cải tiến phải tạo config mới, giữ baseline result và có `baseline vs proposed` ablation.

## 3. Dataset và môi trường

Đọc `DATASET_PATHS.md`. Triết dùng BDD100K, KITTI Tracking và shared Integration manifests. Dữ liệu thật nằm tại `ADAS_DATA_ROOT`, không nằm trong bundle.

```bash
export ADAS_DATA_ROOT='/kaggle/input/<private-dataset-name>'
python -m pip install -e .
python -m pytest tests/detection tests/test_contracts.py tests/test_pipeline.py -q
```

Không bật auto-download checkpoint. Mỗi Kaggle session resume từ checkpoint có SHA-256 và ghi notebook/kernel version.

## 4. Experiment matrix

| Pha | Models | Protocol |
|---|---|---|
| Smoke | YOLOv10n/s/m | Một batch, kiểm tra schema và VRAM |
| Screening | YOLOv10n/s/m | BDD100K, 640x640, max 50 epochs, patience 10, seed 17 |
| Confirmation | Hai ứng viên tốt nhất | Max 100 epochs, patience 15, seeds 17/29/43 nếu quota cho phép |
| Tracking | Detector winner + ByteTrack | Giữ detector output/threshold cố định trước khi tuning tracker |
| Full pipeline | Stack hoàn chỉnh | Shared Integration manifest, frozen lane/depth/TTC |

Detector báo riêng trước tracking: mAP50-95, mAP50, per-class precision/recall, FPS, p95 latency và VRAM. Tracking báo HOTA/IDF1/MOTA khi có GT và phân tích ID switches/trajectory stability.

## 5. Paper-based evidence

| Thành phần | Primary source | Official implementation | Revision/checkpoint | Reproduced result |
|---|---|---|---|---|
| YOLOv10 | https://arxiv.org/abs/2405.14458 | https://github.com/THU-MIG/yolov10 | Điền commit + SHA-256 trước run | Điền sau benchmark |
| ByteTrack | https://doi.org/10.1007/978-3-031-20047-2_1 | https://github.com/ifzhang/ByteTrack | Điền commit/config | Điền sau benchmark |
| BDD100K | https://doi.org/10.1109/CVPR42600.2020.00263 | Official dataset tools | Manifest hash | N/A |

Không lấy bảng benchmark từ blog làm claimed result. Claimed result phải đối chiếu paper theo đúng model/dataset/protocol.

## 6. Workflow

1. Chạy contract notebook và `scripts/verify.*`.
2. Kiểm tra BDD converter, 69.863 labeled train records và không leakage.
3. Chạy smoke cho YOLOv10n/s/m.
4. Screening ba model với config khóa.
5. Confirmation và báo mean/std khi đủ quota.
6. Gắn ByteTrack sau khi khóa detector comparison.
7. Chạy full pipeline replay, xuất visualization và artifacts.
8. Viết methodology, result table, ablation, failure cases và limitations.

## 7. Definition of Done

- Ba YOLOv10 variants có reproducible config/command và detector metrics.
- ByteTrack output có `track_id`, metric tách khỏi detector-only result.
- Có checkpoint/link/hash, TensorBoard, raw evaluator output và failure gallery.
- Full pipeline chạy bằng frozen lane/depth/TTC, xuất JSONL/video đúng contract.
- Runtime cuối được đo lại trên RTX 4060 laptop.
- Người khác có thể làm theo README từ environment sạch.

Artifacts đặt tại `artifacts/detection/<model>/<run_id>/`. Nếu quota không đủ ba-seed confirmation, ghi rõ `compute-limited`; không tạo hoặc nội suy số liệu thiếu.

## 8. Lỗi thường gặp

- Dùng test để tune, đổi augmentation/batch/resolution riêng cho một model.
- Trộn mAP detector với tracking metrics.
- Checkpoint tự tải về nhưng không ghi provenance.
- Frame order sai làm ByteTrack ID switch giả.
- Chỉ báo model inference FPS, bỏ qua preprocessing/postprocessing.

## 9. Timeline cá nhân

Mốc freeze bắt buộc: **10/10/2026**.

- 15-20/09: environment, data checks, smoke và full reference pipeline.
- 21-27/09: screening YOLOv10n/s/m.
- 28/09-03/10: confirmation + ByteTrack ablation.
- 04-06/10: integration replay và runtime.
- 07-10/10: report, clean rerun và handoff.


