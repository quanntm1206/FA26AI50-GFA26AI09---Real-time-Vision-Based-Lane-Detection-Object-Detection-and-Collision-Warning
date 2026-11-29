# Tái lập kết quả — báo cáo Object Review 2 (FA26AI71)

Thư mục này gom **code, seed, config và log** của mọi số liệu trong báo cáo `Bao_cao_Object_Task2_FA26AI71.docx`.
Không chứa dataset, ảnh dashcam hay weights: weights được định danh bằng `best_pt_sha256` trong `run_manifest.json`.

## 1. Danh sách run (30 run, seed 17 / 29 / 43)

- **`RUNS.md`**: bảng gồm seed, số epoch đặt và số epoch đã chạy, epoch tốt nhất (fitness = 0.1·mAP50 + 0.9·mAP50-95), imgsz, batch, optimizer, lr0, mAP50-95 trên BDD val và GPU.
- **`run_manifest.json`**: bản đầy đủ của bảng trên, thêm hyperparameter, nguồn file và sha256 của `best.pt`.
- **`run_configs/<nhóm>/<run>/`**: mỗi run có các file sau:
  - `args.yaml`: config Ultralytics thật của run, gồm seed, `deterministic: true`, lr, epochs, patience.
  - `results.csv`: loss và metric theo từng epoch, là dữ liệu của Hình 7.
  - `result.json`: metric cuối, môi trường (torch 2.11.0+cu128, ultralytics 8.4.171, GPU), sha256 của dataset pack và parent.
  - `data.yaml`: chỉ có ở các run D4 (danh sách train theo fold).
- **Tạo lại thư mục**: `python collect_runs.py`. Script cần đọc `D:/FA26AI71_d4`, `E:/FA26AI71_Quan/transfer/results_all` và WSL `~/adas_object_work`.

| Nhóm | Vai trò trong báo cáo | Config | Seed |
|---|---|---|---|
| `baseline1_yolov10n` | Baseline 1 | `Phân chia/Integration_Triet_Khang/protocol/train_protocol_v1.json`; args của seed 29/43 khớp protocol 100 % | 17, 29, 43 |
| `baseline2_yolov8s` | Baseline 2 | như trên | 17, 29, 43 |
| `d1_rfs960` | V4 = D1 (fine-tune 960 + RFS) | `args.yaml` của seed 17; seed 29/43 chép y nguyên, chỉ đổi seed và parent (`d4_scripts/d1_seeds.py`) | 17, 29, 43 |
| `d4_foldA`, `d4_foldB` | D4 (VN mix, mask on/off, 2 fold) | `docker/d4-train/jobs.json` + `machine/exp/train_d4.py` | 17, 29, 43 |
| `d4c_control_foldA` | Control: cùng số bước nhưng chỉ có BDD | như trên | 17, 29, 43 |
| `d41_foldA` | D4.1 | như trên | 17, 29, 43 |
| `d4h_honly_foldA` | R9: chỉ nhãn người | như trên | 17, 29, 43 |

**Lưu ý:**
- **D1 seed 17**: file `result.json` gốc ghi 0.2999. Số này được chép nhầm từ một checkpoint khác (báo cáo mục 2.3). Số đúng là **0.3332**, lấy từ `d1_bdd_val_same_settings.json`: đo lại `best.pt` ở imgsz 960 với cùng thiết lập như D4.
- **Parent của mọi run D4**: có `parent_best_pt_sha256` bằng sha256 của `best.pt` D1 seed 17 (`f5d7772f…`). Đã kiểm bằng code.
- **Fold B (máy của bạn)**: chỉ có `result.json` gửi về, không có `args.yaml` và `results.csv`.
- **Seed 17 của 2 baseline**: là run theo protocol trên máy mạnh, chỉ có `result.json`.

## 2. Code sinh số liệu và hình

| Báo cáo | Script (trong repo) |
|---|---|
| Train baseline theo protocol | `Phân chia/Integration_Triet_Khang/machine/` (runner, `train_handoff.py`), seed thêm: `repro/d4_scripts/baseline_seeds.py`, `docker/c3-baseline-seeds/` (YOLOv10-N trên RTX 4060) |
| Train D1 seed thêm | `repro/d4_scripts/d1_seeds.py` |
| Train D4 / D4.1 / control / R9 | `docker/d4-train/` (`d4_job.py`, `jobs.json`, `run_jobs.ps1`, `run_native.sh`), `machine/exp/train_d4.py`, `repro/d4_scripts/fold_a*.sh` |
| Gói dữ liệu D4, nhãn người, silver | `dataset/a73/a73_d4_pack.py`, `a73_human_pack.py`, `repro/d4_scripts/build_pack_v2.sh`, `build_silver_v4.sh`, `teacher_pool.sh` |
| Ẩn danh ảnh (EgoBlur) | `repro/d4_scripts/anon_*.{sh,py}` |
| Đánh giá A73 (AP, remap, bootstrap) | `machine/exp/d4_eval.py`, `dataset/a73/a73_eval_review.py`, `repro/d4_scripts/eval_d41.sh`, `final_2fold.sh`, `foldA_test.sh` |
| Ngưỡng conf của car (Hình 4) | `repro/d4_scripts/carconf_eval.sh`, `carconf_summary.py` |
| Recall theo khoảng cách trên KITTI (Hình 5) | `repro/d4_scripts/range_recall.py` |
| Ma trận nhầm lẫn | `repro/d4_scripts/confusion_b.py`, `confusion_b_conf.py` |
| Hình 1–7, bảng tổng hợp, ví dụ lỗi, nhóm lỗi, trùng gần đúng | `docs/reports/review2/charts/*.py` (mỗi PNG có một `.json` số liệu đi kèm) |

Tất cả chạy trong môi trường `Phân chia/Integration_Triet_Khang/env/requirements-integration.txt`, kiểm bằng `gates/gate_env.py` → `ENV PASS`.
Lệnh test: `python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"`.
