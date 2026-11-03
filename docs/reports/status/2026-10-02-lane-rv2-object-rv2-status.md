# Lane RV2 + Object RV2: trạng thái 2026-10-02

## 1. Lane (Quân): goal `lane_quan_sim_demo_20261002` → **NO-GO**

Không phải `lane_software_complete_simulator_demo_ready`. Warning vẫn OFF. Đây **không phải** hệ thống cảnh báo an toàn cho xe thật.

| Phase | Kết quả | Evidence (`E:\FA26AI71_Quan\artifacts\lane\intrusion_next\`) |
|---|---|---|
| A Audit | Xong. 6 baseline: 0 hash mismatch; 42 decision file được index | `ca_phase_a_audit_20261002/inventory_v1.json` (`b751dc54…b0b2d`) |
| B CARLA safe start | **NO-GO**. Đã xác nhận WSL/Docker idle rồi mới dừng; RAM vật lý tụt từ 2.997 xuống 0.009 GiB ở giây ~26, trước khi RPC lên. Đây là lần abort thứ 3 vì RAM vật lý (bx, by, cc). Đã khôi phục Docker | `cc_carla_startup_20261002/decision_v1.json` (`3f946797…0849`) |
| C Nhãn near-wheel | Bị chặn bởi B. 0 ảnh, 0 nhãn | — |
| D Predictor Town04 | Bị chặn bởi C | — |
| E Town05 unseen | Chưa chạy. Lưu ý: road45/30 đã được capture/đánh giá ở aa1/aa4 (2026-09-30), nên lần chạy sau phải ghi rõ là holdout đã từng đánh giá | — |
| F Tests/bàn giao | `pytest tests/lane`: 533 passed, 4 skipped, exit 0; QA tổng hợp của auditor pass | `cd_goal_decision_20261002/decision_v1.json` (`8bfe3455…9f0d`) |
| Báo cáo Task 2 | `.docx` + PDF v2, mọi số đọc từ artifact. V1/V2/ablation ghi `pending` (chưa có run) | `E:\FA26AI71_Quan\artifacts\lane\task2_report\cb_task2_report_20261002\` |

Bản copy báo cáo trong repo: `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx` và `.pdf`.

**Blocker** (cập nhật ở mục 1b):
- ~~RAM không đủ cho CARLA~~: đã giải quyết bằng run `cg`/`cj`.
- Còn lại: gate nhãn của vạch đứt bên phải.
- Còn chờ bên ngoài: người duyệt nhãn, A73, tích hợp Object/Depth.


## 1b. Cập nhật 2026-10-02 (sau): CARLA chạy được trên máy này → nút chặn chuyển sang gate nhãn

Lane vẫn **NO-GO**. Decision mới: `E:\FA26AI71_Quan\artifacts\lane\intrusion_next\ck_goal_decision_20261002\decision_v1.json` (`8dd075ca…1ded`). Bản copy trong repo: `scripts/quan_near_wheel_20261002/goal_decision_ck_v1.json`.

| Bước | Kết quả |
|---|---|
| B: khởi động CARLA (run `cg`, `cj`) | **GO**. Guard tính tới pagefile. Map Town04_Opt nạp bằng `client.load_world` vì tham số map trên dòng lệnh bị CARLA bỏ qua. Sensor sync pass |
| Visual gate | Mount v2 (nhìn từ trên xuống): NO-GO vì lốp che tâm tiếp xúc. v3: trượt gate chiếu tĩnh. **v4 `front_low_out` và v5 `front_low_in_c`: PASS 10/10** |
| C: nhãn Town04 (18 episode, 1.440 frame) | v1 0.285 → v2 0.534 → v3 (hai camera) **0.598 < 0.90 → NO-GO**. Khớp oracle **100%** trên 861 frame có nhãn |
| Nguyên nhân gốc | Biên phải là **vạch trắng đứt**; khoảng hở rơi vào cửa sổ quanh bánh, mà prompt cấm nội suy khi chưa khóa mô hình bất định. Biên trái (vàng liền) đạt 0.904 / 0.908 trên straight/slope; curve/left chỉ 0.412 |
| D/E | Chưa chạy (không fit predictor khi gate nhãn chưa đạt). Town05 chưa dùng |

Bước tiếp theo:
- Khóa trước một mô hình "cùng boundary" theo chiều dọc cho vạch đứt, có ngưỡng bất định.
- Gán nhãn lại chỉ trên Town04, giữ gate 0.90.


## 1c. Cập nhật cuối 2026-10-02: đã chạy đủ mọi phase A→F → **NO-GO ở gate predictor**

Decision: `E:\FA26AI71_Quan\artifacts\lane\intrusion_next\cm_goal_decision_20261002\decision_v1.json` (`acaf0e79…04dc`). Bản copy trong repo: `scripts/quan_near_wheel_20261002/goal_decision_cm_v1.json`.

| Gate | Kết quả |
|---|---|
| Nhãn Town04 (luật v6: chiếu đa camera xuống mặt đường + bám cùng boundary) | **PASS**: coverage 0.9924, khớp oracle 0.9979 |
| Nhãn Town05 | PASS: coverage 0.9917, khớp oracle 0.9968 |
| Predictor Town05 (frozen `profile_town04_v1.json`, biến thể temporal_causal) | **FAIL**: coverage 0.089, F1 0.712, stay FP 1.0 |

Nguyên nhân gốc của predictor:
- Feature có sẵn dùng biên trong vùng gần 0–5 m, nhưng camera onboard chỉ nhìn thấy mặt đường từ khoảng 5 m.
- Sau khi vượt vạch, slot ego của UFLD nhảy sang boundary kế tiếp (mất định danh boundary).

Warning OFF. Test: `test_pipeline_ch.py` 12 passed. Còn chờ: người duyệt nhãn, A73, tích hợp Object/Depth.

## 2. Object RV2: YOLOv10 / YOLO11 / YOLOv8

- Package: `D:\Object RV2\`. Bản sao code nằm ở `object_rv2/` trong repo này.
- Chia 3 máy theo params: v10 nhẹ nhất, 11 vừa, v8 nặng nhất.
- Protocol khóa trong `object_rv2/common/protocol.json`.
- Dataset là một file duy nhất: `E:\Đồ án\data\packages\bdd100k_det_yolo_v1.zip`, SHA-256 `49948bc88abe3a81fb7337bd14dc63cd07978035c0f91fcc931843f6f2dc84cc`. Gồm train 69,863 / val 10,000; đã verify CRC.
- Kết quả train mAP: **pending**. Ba máy chưa chạy, nên chưa có số nào được điền.
- Đã đo thật pipeline song song Lane + Object + Depth trên RTX 5060 Ti: xem `object_rv2/parallel_pipeline/RESULTS.md`.
