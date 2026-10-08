# AGENTS.md — agent trên máy Khang (nhánh `khang/pipeline-handoff-20261007`)

Bạn là agent code cho **Khang** (phần Depth + Fusion + TTC + Cảnh báo). Object + Lane đã có sẵn và đã kiểm; nhiệm vụ là ráp
pipeline hoàn chỉnh và nộp bài role `khang`. Đọc theo thứ tự:
1. `HANDOFF_KHANG/README.md` (trong zip: `README.md`) — gửi gì, trạng thái, lệnh chạy, giới hạn đã đo.
2. `Phân chia/Integration_Triet_Khang/runtime/README.md` — CLI + output + hook contract.
3. `Phân chia/Integration_Triet_Khang/REQUIREMENTS.md` (DEP / FUS / INT), `interfaces/INTERFACES.md` (mục "Khang"),
   `KHANG_DEPTH_INTEGRATION.md` (size prior, vehicle_type), `SUBMISSION_LAYOUT.md` (mục Khang).

## 0. Chuẩn bị máy (dừng và hỏi Khang trước khi cài phần mềm hệ thống: driver, Python, Git)
- GPU NVIDIA ≥ 8 GB, driver ≥ 570.65 (Windows) / ≥ 570.26 (Linux). Python **3.11**.
- `run_machine.ps1 -SetupOnly -Author Khang` (Windows) hoặc `run_machine.sh --setup-only --author Khang` (Linux/WSL) trong
  `Phân chia/Integration_Triet_Khang/machine/` → phải in `ENV PASS` (gồm ONNX Runtime chạy CUDA thật). Không cài package tay, không đổi version.
- `<venv python> -m pip install -e . --no-deps` ở gốc repo (cho `import adas_baselines`).
- Weights + lane ONNX + profile camera: lấy từ zip `10_KHANG_PIPELINE_V22.zip` (Drive `ADAS/upload_packages/` hoặc GitHub Release
  `khang-pipeline-v2.2-20261009`; gói 07/08/09 đã cũ),
  kiểm sha256 theo `.sha256.json`. **Không commit weights/ONNX/dataset vào git.**
- Dataset: KITTI Tracking (`00_SHARED_INTEGRATION.zip` → `canonical/KITTI/Tracking`, cần `training/image_02`, `calib`, `label_02`), BDD100K
  theo `DATA_LOCATIONS.md` trên Drive `ADAS`. Không đưa ảnh dataset vào git, issue, chat hay dịch vụ ngoài (license).

## 1. Kiểm khởi động (bắt buộc, dán output vào báo cáo)
```
python -m pytest -q -p no:cacheprovider "Phân chia/Integration_Triet_Khang/gates/tests"      # tất cả pass (skip do thiếu scipy là bình thường)
python "Phân chia/Integration_Triet_Khang/runtime/parallel_perception.py" --images <KITTI>/training/image_02/0000 --out-dir <tmp>/par0 \
  --det-result <zip>/models/result_yolov8s_seed17.json --mask-result <zip>/models/result_yolov8s-seg_ft960_seed17.json \
  --vt-car-result <zip>/models/result_yolo11s-cls-car_seed17.json --vt-truck-result <zip>/models/result_yolo11s-cls-truck_seed17.json \
  --lane-roles "Phân chia/Integration_Triet_Khang/quan_provides/lane_roles.json" --onnx-dir <zip>/models/lane_onnx \
  --camera <zip>/camera_profiles/kitti_tracking/0000.json --every depth=3 --source-fps 10 --fusion-hook example_fusion_hook:hook
```
Đối chiếu với `<zip>/samples/kitti_0000/parallel_v22_live10fps/` (có thêm `parallel/corridor_frames.jsonl`): số frame gần bằng (live 10 FPS có thể bỏ vài frame tuỳ GPU), detection
cùng vị trí ở các frame chung (FP16 + GPU khác có thể lệch rất nhỏ). Mặc định CLI theo `protocol/tracking_protocol_v2.json` — không tự đổi.
`run_manifest.json` phải ghi lane provider `CUDAExecutionProvider`; nếu là CPU → sửa môi trường (chạy lại `gates/gate_env.py`), không bỏ qua.

## 2. Việc cần làm
Code mới đặt trong `Phân chia/Integration_Triet_Khang/khang/` (tạo mới): `fusion_hook.py` (hàm `hook`), test trong `khang/tests/`.
Dùng `two_wheelers` (mục v2.1 của README) cho xe máy/xe đạp thay vì box rider/xe rời. Chọn đối tượng tính TTC theo `frame["corridor"]`
(mục v2.2): `ego` → TTC; `adj_*`/`straddling` → TTC + canh cắt làn; `watch` → theo dõi; corridor `virtual` hoặc adjacent `assumed` không được
nâng mức cảnh báo (fail-closed). Corridor chỉ là bộ lọc ứng viên: quan hệ làn cuối cùng vẫn dùng `classify_track_lane_relation` với `lane_ground`. Làm theo bảng mục 5 của README: depth trong box → cue size (+ vehicle_type) / ground-contact → `fuse_range_cues` → `GeometricRangeFilter`
(mỗi `track_id` một instance, reset khi track mất) → `estimate_ttc` → `TrackFootprint` + `classify_track_lane_relation` (biên làn lấy từ
`lane_ground`, quá 300 ms = stale) → `classify_warning` → row `track_range_risk_v1`.
Luật fail-closed (REQUIREMENTS.md FUS-02): cue cũ > 300 ms, không cue hợp lệ, cue lệch > 3σ, đổi track_id → giá trị null + reason code;
TTC null khi không tiến lại gần; lane không hợp lệ / thiếu calib → quan hệ làn UNKNOWN → không coi là trong làn.
Depth map trong hook ở **độ phân giải model** (`depth["input_wh"]`), box ở **ảnh gốc** (`frame["image_wh"]`) → phải scale box trước khi lấy median.
Depth có thể là của frame trước (`--every depth=3`): dùng `ages_ms["depth"]`, quá 300 ms thì bỏ cue depth.

## 3. Kiểm trước khi báo xong
- `pytest` toàn bộ `gates/tests` + `khang/tests` pass.
- Chạy (b) với `--fusion-hook khang.fusion_hook:hook` trên ít nhất KITTI 0000–0003: `FUSION_HOOK_ERROR` = 0, `track_range_risk.jsonl` qua
  schema; tự đối chiếu khoảng cách với GT KITTI `label_02` (location z ≈ khoảng cách dọc) và ghi MAE theo class.
- Bài nộp: `python gates/gate_handoff.py --role khang --submission <sub> --out <sub>.gate_report.json` → dán dòng `OVERALL ...`.
  **Không bao giờ báo "xong" khi gate chưa chạy.**

## 4. Cấm
- Không sửa: `src/adas_baselines/contracts*.py`, `pipeline.py`, evaluator, class order, `Phân chia/Integration_Triet_Khang/protocol/*.json`,
  `contracts/*`, `quan_provides/*`, `runtime/lane_runtime.py` decode, weights/ONNX. Cần đổi → báo Quân (mở issue/nhắn) kèm lý do.
- Không dùng BDD100K test / sealed integration test để chỉnh tham số. Không tune size prior trên tập CARLA dùng cho FUS-03.
- Không ghi đè output/run cũ (runtime tự từ chối), không xoá run cũ, không force-push.
- Commit trên nhánh này hoặc nhánh con `khang/<việc>`; không commit dataset, `.venv`, `*.pt`, `*.onnx`, thư mục output.
