# Gói tích hợp Triết + Khang (v1) — BẮT ĐẦU TẠI ĐÂY

**Mục tiêu.** Object/Tracking của Triết chạy chung với Depth/TTC của Khang và Lane của Quân: ba model chạy đồng thời theo thời gian thực, mỗi track có khoảng cách, TTC và quan hệ với làn. Quân dùng lại được trực tiếp.

**Phân vai.**

| Người | Làm | Không làm |
|---|---|---|
| Triết | Train **yolov10s, yolo11s, yolov8s** (detection) + **yolo11s-seg, yolov8s-seg** (mask bắt buộc), tracking_protocol_v2 (yolov8s detect / imgsz 960 / BoT-SORT), xuất `track_frame_v1`, đo latency | Không sửa contract dùng chung, không đổi class order |
| Khang | Depth Anything V2 Metric, **fusion** box/mask → khoảng cách → TTC → quan hệ làn → mức rủi ro, đánh giá trên CARLA | Không tune prior/threshold trên tập đánh giá |
| Quân | Lane ONNX (`quan_provides/`), contract + gate trong gói này, chạy gate, review | Không train lại model của Triết/Khang |

Triết và Khang tự dựng code và môi trường. Gói này chỉ định **phải giao gì** và **kiểm bằng gì**.

## Chia máy cho phần Object (yếu → vừa → mạnh)
Khớp 3 thư mục máy của `object_rv2/`. Chi tiết: `protocol/machine_assignment_v1.json`.

| Máy | Mức | Train | Gate phải PASS |
|---|---|---|---|
| `machine_1_light` | **YẾU** | `yolov10s` (chỉ detection; YOLOv10 không có `-seg`) | DET-01, DET-02 |
| `machine_2_medium` | **VỪA** | `yolo11s` + `yolo11s-seg` | DET-01/02, SEG-01/02 |
| `machine_3_heavy` | **MẠNH** | `yolov8s` + `yolov8s-seg` (+ tracking_protocol_v2: yolov8s detect, imgsz 960, BoT-SORT) | DET-01/02, SEG-01/02, TRK-01, OUT-01..03 |
| RTX 4060 laptop | **MÁY ĐO CHUNG** | — (gom 5 `best.pt`) | RT-01, INT-01, INT-02 |

Cả 3 máy dùng cùng env, protocol, seed 17. Tốc độ train giữa các máy **không** được so sánh. Latency chỉ lấy từ máy đo chung.

### Mỗi máy một nhánh — pull về là chạy
| Nhánh | Máy |
|---|---|
| `object/machine-1-light-yolov10s` | YẾU |
| `object/machine-2-medium-yolo11s` | VỪA |
| `object/machine-3-heavy-yolov8s` | MẠNH |

Mỗi nhánh có `AGENTS.md` (+ `CLAUDE.md`) ở gốc repo để agent biết phải làm gì, và `machine/THIS_MACHINE.json` để runner tự chọn model. Một lệnh làm hết: venv Python 3.11 → torch 2.11.0 cu128 + `ultralytics==8.4.171` → kiểm env → kiểm sha dataset → smoke → train → đóng gói `handoff_<máy>_*` → chạy gate:
```powershell
& ".\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1" -DetZip <bdd100k_det_yolo_v2.zip> [-SegZip <bdd100k_insseg_yolo_v1.zip>] -Author <tên>
```
```bash
bash "Phân chia/Integration_Triet_Khang/machine/run_machine.sh" --det-zip <zip> [--seg-zip <zip>] --author <tên>
```
Bước đầu tiên runner tự chạy `machine/preflight.py` (driver ≥ 570.65 Win / ≥ 570.26 Linux, Python 3.11, ổ đĩa, git, mạng, dataset); FAIL thì dừng kèm cách sửa. Máy mạnh thêm `-Kitti <KITTI/Tracking>` để làm TRK-01 + OUT-01..03. Máy đo chung / chỉ dựng env: `-SetupOnly`. Toàn bộ yêu cầu máy + package: `env/README.md` và `AGENTS.md` của từng nhánh.
Không có trong git (phải copy tay): file dataset `*.zip` **kèm** `*.zip.sha256.json`. Cần sẵn trên máy: driver NVIDIA, Python 3.11, internet (tải torch + weight COCO chính thức). Thư mục làm việc mặc định `~/adas_object_work`, nằm ngoài repo để tránh lỗi đường dẫn quá dài trên Windows.
Gộp 3 máy (Triết): `python machine/submission_tools.py merge --inputs <h1> <h2> <h3> --env-json <gate_env.json> --out <triet_run> --author <tên>`.

## Đọc theo thứ tự
1. `REQUIREMENTS.md` — từng REQ, owner, ngưỡng số, bằng chứng cần nộp.
2. `env/README.md` — môi trường chung (Python 3.11, torch 2.11.0 cu128, ultralytics 8.4.171).
3. `protocol/train_protocol_v1.json` — protocol train đã khoá (kế thừa nguyên `object_rv2/common/protocol.json`).
4. `contracts/` — JSON Schema cho mọi file trao đổi, map class, mẫu size prior.
5. `interfaces/INTERFACES.md` — luồng dữ liệu, hàm có sẵn cần tái dùng (file:line), phần còn thiếu phải viết.
6. `SUBMISSION_LAYOUT.md` — cấu trúc thư mục nộp + cách tạo `manifest.json`.
7. `dataset/BDD100K_INSSEG.md` — dữ liệu mask (đang chờ người dùng tải).
8. `quan_provides/` — lane model, hash, cách lấy biên làn trên mặt đường.

## Kiểm bài nộp
```bash
python gates/gate_env.py --out <run_id>/env/gate_env.json          # chạy trong đúng env, đúng máy
python gates/gate_handoff.py --role triet --submission <run_id> --out <run_id>_gate_report.json
```
`READY` (exit 0) = mọi REQ PASS. `PROVISIONAL` = đạt ngưỡng runtime nhưng chưa đo trên RTX 4060 laptop. Mẫu bài nộp đạt chuẩn (dữ liệu giả): `gates/fixtures/example_pass/`. Gate chỉ dùng stdlib, chạy được trước khi có môi trường.

Test của chính gate: `python -m pytest -q gates/tests`.

## Mốc đề xuất
1. **ENV-01** cả hai PASS.
2. Triết: DET-01/02 (3 model det) → TRK-01 → OUT-01/02 trên một clip của Integration dev.
3. Người dùng tải ins_seg → Quân build pack, ghi sha → Triết làm SEG-01/02, OUT-03.
4. Khang: DEP-01, FUS-01, FUS-02 trên chính `track_frames.jsonl` Triết nộp; FUS-03 trên CARLA.
5. Tích hợp trên RTX 4060 laptop: RT-01, INT-01, INT-02 → chọn stack theo `Phân chia/integration_pipeline_selection_protocol.md`.

## Giới hạn đã biết
- YOLOv10 không có bản `-seg` chính thức. Vì vậy v10s chỉ dùng depth vùng lõi box và phải ghi rõ đây là fallback.
- Chưa có risk theo từng track trong `contracts_v2.py`; dùng `contracts/track_range_risk_v1.schema.json`.
- Cảnh báo (`presentation`) luôn `OFF` ở v1. Không phải hệ thống an toàn cho xe thật.
