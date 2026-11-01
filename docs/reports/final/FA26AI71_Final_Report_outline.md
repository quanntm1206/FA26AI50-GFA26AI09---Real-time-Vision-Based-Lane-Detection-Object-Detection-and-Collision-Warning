# FA26AI71 final report: outline

Purpose: the skeleton of the Task 3 report. Each section states the claim it must prove, then the evidence.
Rules: a `K:` token in braces is a number from `docs/key_numbers.json`; `{{NAME}}` is a result still running; `chart:` is a file under
`docs/reports/`. Run `python scripts/tidy/build_final_report.py check` before filling in text.
Starting points: `Bao_cao_Object_Task2_FA26AI71_v2_7lop` and `Bao_cao_Lane_Task2_FA26AI71_v2` (Desktop, `Báo cáo Task 2`).
Numbers that changed since those reports: `stale_numbers.md`.

## Tóm tắt
Claim: một camera, không cần lidar, cho ra làn, vật thể và cảnh báo trên phần cứng rẻ; nêu rõ phần nào đạt, phần nào chưa.
- Object: D1 vs mô hình cuối, `{{W2_WINNER}}`.
- Lane: F1, latency.
- Cảnh báo: false onset / 10 phút và CARLA closed-loop.
- Hệ thống: FPS so với 29.5.

## 1. Bài toán và phạm vi
Claim: bối cảnh giao thông VN khác BDD, và điện thoại rẻ là phần cứng đích.
- Luật TT 38/2024: quãng phát hiện cần theo tốc độ (44 m ở 50 km/h, 56 m ở 60 km/h, 86 m ở 80 km/h).
- Non-goal: không điều khiển xe; không tuyên bố an toàn thực địa.

## 2. Dữ liệu và nhãn
Claim: nhãn đánh giá quyết định kết luận, nên chúng được dựng và kiểm như một phần của phương pháp.
- Nguồn, license, session split, embargo 850 frame.
- Chuỗi GT1 → GT3c → GT4 → `{{GT4W2}}` → `{{GT5}}`, kèm thiên lệch đề xuất.
- GT4 làm AP7 tụt từ 0.60 xuống 0.44–0.45 mà chênh lệch model giữ nguyên: 1378/1687 vật thêm chỉ được thấy ở conf < 0.25, không phải do box nhỏ.
- Pilot tự gán nhãn GT5 trượt gate (recall 0.61), nên vẫn cần nhãn người độc lập.
- κ người-agent: `{{KAPPA}}` (chờ duyệt mù).

## 3. Object detection
Claim: fine-tune VN có lợi thật, và mọi lựa chọn đều qua luật chốt trước.
- 3.1 Baseline và gap analysis.
- 3.2 D1 → D4 → D4-7c: `{K:d47c_minus_d1_gt4_A}`, `{K:d47c_minus_d1_gt4_B}`, `{K:ap7_d47c_gt4_A}`, `{K:ap7_d47c_gt4_B}`.
- 3.3 W2: R1 imgsz 1280 `{{W2_R1}}`, R3 oversample xe nhỏ `{{W2_R3}}`, quyết định `{{W2_DECISION}}`.
- 3.4 Bỏ pedestrian + bicycle: B0 `{K:ap5_b0_A}`, `{K:ap5_b0_B}`; R5 `{{R5_VERDICT}}`; chi phí an toàn `{{R5_PED_COST}}`.
- 3.5 Box nhỏ theo từng tầng: precision box < 16 px là 0.72–0.87, không thua box lớn; giữ ở detector, xử lý ở luật cảnh báo.
- 3.6 Ablation, phân tích lỗi, kết quả âm (D4.1, D4.2, 7-class training, ...).
- chart: `Task2_Report_charts/figures/q_det_versions.png`, `review2/charts/`.

## 4. Lane
Claim: CLRNet giữ chất lượng trên dữ liệu thật, và có đường xuống điện thoại.
- CULane, CARLA, A73, loại vạch.
- Pipeline event: crossing, đổi làn, ego corridor.
- Mô hình 640×256 cho điện thoại: `{{E5_LANE_G4}}`.
- chart: `Task2_Report_charts/figures/c_culane.png`, `k_lane_method.png`, `m_marking_real.png`.

## 5. Khoảng cách, TTC và cảnh báo
Claim: TTC từ tỉ lệ box dùng được ở gần, ở xa bị nhiễu; luật cảnh báo là nơi đúng để xử lý.
- Box-for-TTC: `{K:ttc_mae_base}`, `{K:ttc_mae_d1_minus_base}`.
- False onset A73: dev 23.0 / 10 phút (FAR 49/86), test 7.3 / 10 phút (FAR 18/32).
- Cổng theo px âm; cổng khoảng cách ước lượng 56 m: FAR giảm 55% dev, 56% test, false onset test 7.3 → 4.0 / 10 phút, CARLA không mất cảnh báo. Exploratory.
- chart: `Task2_Report_charts/figures/t_crash_closed_loop.png`, `t_depth.png`.

## 6. Tích hợp và triển khai
Claim: nêu đúng khoảng cách tới real-time và nguyên nhân.
- Latency detector: `{K:latency_960_fp16}`, `{K:latency_1280_fp16}`. Máy đo phải ghi rõ, số RTX 5060 Ti không so thẳng với RTX 4060.
- Toàn hệ thống 17.9 so với 29.5 FPS: `{{INT_FPS}}`.
- Model điện thoại: `{{E5_G1}}`, `{{E5_WINNER}}`.
- chart: `Task2_Report_charts/figures/s_latency_size.png`, `v_e2e.png`.

## 7. Đánh giá rủi ro và hạn chế
- Nhãn: A73 1 ngày, ban ngày; dashcam nguồn khác, 129/597 frame eval là ban đêm; 1 thành phố; agent gán nhãn (`human_verified=false`).
- Thống kê: 2 fold, 11–12 cụm session; các lựa chọn post-hoc được ghi rõ.
- An toàn: A73 không có onset TRUE_HAZARD, nên false alarm đo được nhưng miss chỉ đo trên CARLA.
- Quyền riêng tư: A73 chưa làm mờ.

## 8. Kết luận và hướng tiếp
- Quyết định chốt theo module.
- D5: `docs/reports/review2/d5_preregistration.md` (nhánh `object/exp-small-box-gt5`).
- Mở tập embargo một lần.

## Phụ lục
- Bảng pre-registration và deviation.
- Bảng nguồn số liệu từ `docs/ARTIFACTS.md`.
- Tái lập: lệnh, commit, seed.
