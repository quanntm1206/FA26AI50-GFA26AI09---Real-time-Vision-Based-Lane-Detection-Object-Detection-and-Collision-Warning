# Task 2 — phần Lane: code, seed, config để tái lập số trong báo cáo

Báo cáo: `Bao_cao_Lane_Task2_FA26AI71.md` (bản docx nộp cho thầy build từ file này bằng `analysis/md_to_docx.py`).
Trong báo cáo, đường dẫn `lane_charts/...` tương ứng thư mục `analysis/` ở đây.

Không có trong repo (theo luật dự án): ảnh/video dataset (CULane, BDD100K, CARLA render, A73), checkpoint `.pt/.pth/.onnx`,
nhãn A73. Mọi checkpoint được định danh bằng SHA-256 trong `provenance/lane_run_provenance.json`; vị trí dữ liệu xem
`E:\Đồ án\data\DATA_LOCATIONS.md`.

## Môi trường

| Việc | Môi trường | Phiên bản |
|---|---|---|
| Train + chấm CULane (UFLD, LaneATT, CLRNet) | WSL2 Ubuntu, conda env `adas-lane-baselines`, RTX 5060 Ti 16 GB, driver 610.88 | Python 3.11.16, torch 2.11.0+cu128 (CUDA 12.8), torchvision 0.26.0, numpy 1.26.4 |
| Script phân tích (`analysis/`, `posthoc_c16u_a73/`) | Windows, Python 3.12.10 | numpy 2.4.6, Pillow 12.2.0, opencv 4.13.0, onnxruntime 1.26.0 (CPU), torch 2.13.0+cpu, matplotlib 3.11.2 |

Code của model nằm trên nhánh này: `scripts/train_official_lane.sh` (train 3 model, có `--seed`, đặt `PYTHONHASHSEED`),
`scripts/run_seeded_python.py`, `scripts/freeze_quan_lane_checkpoint.py` (khoá checkpoint trên val, ghi SHA),
`scripts/finalize_quan_lane_culane.py` + `scripts/finalize_clrnet_culane.py` (chấm test một lần, evaluator chính thức),
`src/adas_baselines/lane/rv2|rv3/` (loại vạch C13–C16, ablation), `src/adas_baselines/app/` (pipeline điện thoại/PC).

## Số trong báo cáo → cách tái lập

| Số / bảng trong báo cáo | Seed / config | Lệnh | Output |
|---|---|---|---|
| Bảng 4, 10: F1 CULane val/test 3 model × 3 seed | seed 17/29/43; config từng run ở `provenance/configs/<run>/` (SHA khớp với file chấm) | train: `scripts/train_official_lane.sh --model <m> --run-id <run> --seed <s> --execute` (UFLD seed 29/43: `train_scripts/ufld_seed.sh <s>`); khoá: `scripts/freeze_quan_lane_checkpoint.py`; test: `scripts/finalize_quan_lane_culane.py` (lệnh đầy đủ từng run trong `provenance/lane_run_provenance.json`, trường `selection_command`, `test_command`) | `<artifacts>/experiments/<run>/validation/checkpoint_selection.json`, `finalization/test_evaluation_report.json`; tổng hợp: `python provenance/collect_lane_provenance.py` |
| Bảng provenance (seed, epoch, SHA, commit) | — | `python provenance/collect_lane_provenance.py` | `provenance/lane_run_provenance.{json,md}` |
| 1.2.1 Kiểm trùng CULane | dHash 64-bit ≤ 3, rồi 256-bit | `python analysis/culane_near_dup.py`, `python analysis/culane_near_dup_verify.py` | `analysis/culane_near_dup*.json` |
| 1.2.1 Kiểm trùng BDD | thứ tự ảnh trong `bdd100k_labels_images_train.json`; cùng ngưỡng | `python analysis/bdd_near_dup.py` (~15 phút) | `analysis/bdd_near_dup.json` |
| 1.4 / Bảng 12 ablation oversampling (calibration) | seed 0/1/2 | `python -m adas_baselines.lane.rv3.imbalance_ablation train --seed S`, rồi `... compare` | `imbalance_ablation_v1.json`; biểu đồ: `python analysis/lane_imbalance_before_after.py` |
| 1.4 / Bảng 12 C16U trên A73 (post-hoc) | model theo SHA trong `imbalance_ablation_v1.json`; τ 0.5 / 0.54 | `python posthoc_c16u_a73/score_c16u_h3v2.py` (tự kiểm: phải tái tạo 100% dự đoán đã lưu của C16/C16b, nếu không thì dừng) | `posthoc_c16u_a73/c16u_h3v2_posthoc_v1.json` |
| §3.3 / Bảng 12 C14 vs C16 ghép cặp trên A73 (post-hoc) | model C14 theo SHA trong `bdd_c14_selection_v1.json` (τ 0.5, f_min 0.2) | `python posthoc_c14_a73/score_c14_h3v2.py` (tự kiểm: phải tái tạo engine gốc trên toàn bộ BDD val, 0 biên lệch, nếu không thì dừng) | `posthoc_c14_a73/c14_h3v2_posthoc_v1.json` |
| H3 v2 A73 (0.991) | protocol `h3v2_scoring/h3v2_protocol_v1.json` | `h3v2_scoring/stage1_geometry.py`, `stage2_score.py` (one-shot), `bootstrap_by_clip_v1.py` | `h3v2_scoring/decision_h3v2_v1.json`, `bootstrap_by_clip_v1.json` |
| Bảng 8 CI theo map CARLA | bootstrap theo episode, 2.000 lần, seed 17 | `python analysis/carla_map_ci.py` | `analysis/carla_map_ci.json` |
| Bảng 9 F1 cán vạch theo sự kiện | gộp hở ≤ 5 frame, dung sai ±5 frame, bootstrap seed 17 | `python analysis/carla_event_f1.py` | `analysis/carla_event_f1.json` |
| 3.7 Phân nhóm lỗi | toàn bộ lỗi | `python analysis/lane_failure_groups.py` | `analysis/lane_failure_groups.{json,png}` |
| 3.7 Ca lỗi cụ thể CULane (Hình 17) | ảnh lỗi đầu tiên sau xáo ngẫu nhiên seed 17, mỗi scenario 1 ảnh | `python analysis/lane_failure_examples.py` (đọc ảnh CULane; ảnh dataset không vào repo, chỉ hình ghép đã thu nhỏ) | `analysis/lane_failure_examples.{json,png}` |
| 3.6 Đường loss | — | trong WSL: `python analysis/lane_loss_curves.py /mnt/e/FA26AI71_Quan/artifacts/experiments /mnt/d/FA26AI71_lane_seeds` | `analysis/lane_loss_curves.{json,png}` |
| Bảng 4 trong báo cáo (vá bảng) | — | `python analysis/fill_lane_seeds.py` | `analysis/lane_seed_results.json` |

Đã kiểm khi đưa vào repo (25/10/2026): chạy lại `carla_map_ci.py`, `carla_event_f1.py`, `lane_failure_groups.py`,
`lane_imbalance_before_after.py`, `lane_loss_curves.py` từ thư mục này → JSON giống từng byte với bản dùng trong báo cáo;
`collect_lane_provenance.py` cho lại đúng 18 số val/test của Bảng 4.

## Giới hạn tái lập (đã ghi trong báo cáo, mục 5, hạn chế 14)

- Đường dẫn dữ liệu trong script là đường dẫn tuyệt đối trên máy của nhóm (`E:/FA26AI71_Quan/artifacts`, `E:/Đồ án/data`); máy khác cần sửa hằng số đầu file.
- CLRNet train qua nhiều lần resume; chưa kiểm tính tất định (bit-exact) giữa các lần chạy.
- Kết quả đổi làn A73 dựa trên nhãn silver và video không công bố, người ngoài không tái lập độc lập được.
- `train_scripts/` là bản sao các script WSL đã dùng (`~/khang_proto_v1/`), giữ nguyên đường dẫn gốc.
