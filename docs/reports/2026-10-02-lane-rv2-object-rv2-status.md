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

Bản copy báo cáo trong repo: `docs/reports/Quan_Task2_Lane_Report_v2.docx` và `.pdf`.

**Blocker:**
- Host có 15.35 GiB RAM, không đủ cho CARLA 0.9.16 Town04_Opt. Cần máy ≥32 GiB RAM, hoặc một phiên Windows sạch.
- Chưa có runner capture liên tục.
- Còn chờ bên ngoài: người duyệt nhãn, A73, tích hợp Object/Depth.

## 2. Object RV2: YOLOv10 / YOLO11 / YOLOv8

- Package: `D:\Object RV2\`. Bản sao code nằm ở `object_rv2/` trong repo này.
- Chia 3 máy theo params: v10 nhẹ nhất, 11 vừa, v8 nặng nhất.
- Protocol khóa trong `object_rv2/common/protocol.json`.
- Dataset là một file duy nhất: `E:\Đồ án\data\packages\bdd100k_det_yolo_v1.zip`, SHA-256 `49948bc88abe3a81fb7337bd14dc63cd07978035c0f91fcc931843f6f2dc84cc`. Gồm train 69,863 / val 10,000; đã verify CRC.
- Kết quả train mAP: **pending**. Ba máy chưa chạy, nên chưa có số nào được điền.
- Đã đo thật pipeline song song Lane + Object + Depth trên RTX 5060 Ti: xem `object_rv2/parallel_pipeline/RESULTS.md`.
