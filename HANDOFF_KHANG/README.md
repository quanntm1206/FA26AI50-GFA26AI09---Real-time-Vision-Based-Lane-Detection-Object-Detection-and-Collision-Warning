# Bàn giao cho Khang — pipeline ADAS hoàn chỉnh (Object + Lane đã xong, Khang ráp Depth + Fusion + Cảnh báo)

Ngày: 2026-10-09 (bản v2.2; v2 2026-10-08, bản đầu 2026-10-07) · Người gửi: Quân · Nhánh GitHub: `khang/pipeline-handoff-20261007` · Gói: `10_KHANG_PIPELINE_V22.zip`

## Có gì mới ở v2.2 (2026-10-09) — dùng gói 10 (model giống gói 08/09)
**Ego corridor** = làn đang đi + làn liền kề, luôn có kể cả khi không thấy vạch (lane ảo) → mỗi xe/người được gắn **bin** để Khang biết tính TTC cho ai.
| Thay đổi | Số đo / bằng chứng (`reports/corridor/`, chi tiết `KHANG_DEPTH_INTEGRATION.md` mục "Ego corridor") |
|---|---|
| Stream mới `corridor_frames.jsonl` (`contracts/corridor_frame_v1.schema.json`, validator `gates/corridor_frames_check.py`), bật mặc định khi có det + lane + camera; hook nhận `frame["corridor"]` (chữ ký hook không đổi) | KITTI 0000 song song: corridor 0.65 ms p50 |
| `bin` mỗi road user / `two_wheelers`: `ego` → **TTC**; `adj_left`/`adj_right` hoặc `straddling` → **TTC + canh cắt làn**; `watch` → VRU sát corridor hoặc vận tốc ngang dự đoán vào corridor trong 2 s; `outside`/`unknown` → bỏ qua | A73: xe vượt lane trái → `adj_left`, xe khách xa 100 m cùng làn → `ego` (tới 150 m) |
| Corridor `detected` (theo CLRNet) → `held` ≤ 2 s → `virtual` (thẳng, vị trí/độ rộng trung vị đã học); `virtual` / adjacent `assumed` = **không phải đo thật** → chỉ giảm mức, không được nâng cảnh báo dựa trên chúng | mất vạch: sai số biên làn ở 20 m 0.18 m (2 s), lane ảo 0.21 m (median) |
| Lane liền kề theo vạch thật: 3 làn A|B|C — đi A chỉ xét B, đi B xét A+C, đi C xét B | thấy vạch ngoài → `detected`, không → `none` (lề khẩn cấp đôi khi bị tính là làn: dư, an toàn) |
| Detector **vẫn chạy cả khung** (cắt ảnh theo corridor bị loại) | KITTI: crop làm mất 1.7–4.1 điểm recall trong corridor, VRU tới −9.8 điểm, chỉ lợi ~1 ms |
| Profile camera A73 đã hiệu chỉnh **yaw** (trước = 0, thực tế 2.4–4.3°: lệch ngang ~2.5 m ở 40 m); dữ liệu hiệu chỉnh ở file `<session>.calibration.json` | profile chính đúng `camera_profile_v1` |

## Có gì mới ở v2.1 (2026-10-08 tối) — dùng gói 09 (model giống gói 08)
| Thay đổi | Số đo / bằng chứng |
|---|---|
| **`two_wheelers`** (mới, tuỳ chọn trong `track_frame_v1` v1.1): mỗi xe máy/xe đạp + người lái = **1 đơn vị** (box hợp, điểm chạm = mép dưới box xe, `subtype`, `ridden`, `track_id`) — dùng cho khoảng cách/TTC/quan hệ làn thay vì 2 box rời | KITTI `Cyclist` (1 box người+xe): recall@IoU0.5 box rider riêng 0.16–0.24 → **đơn vị 0.41–0.48**, IoU TB 0.21 → 0.30–0.32 |
| `contracts/class_mapping_v2.json` + `size_prior_v1.template.json` mục `two_wheeler_units` (motorcycle/bicycle × ridden/parked) | Khang điền L/W/H/sigma + nguồn |
| **Lưu ý VN**: detector (học BDD-Mỹ) gọi xe tay ga VN là `bicycle` và người lái là `pedestrian` khá thường | A73 (SG–Vũng Tàu): 30/32 box `bicycle` (cao ≥ 40 px) là xe máy → dùng `two_wheelers`, coi `subtype` chỉ là gợi ý |
| `ridden` chưa tin được khi người lái bị sót (đơn vị chỉ có xe) | đừng dùng `ridden=false` để coi là xe đỗ |
| Confidence detector: ECE 0.06–0.10 (BDD val), temperature scaling không cải thiện → dùng trực tiếp, sai số ~±0.1 | `calibration` trong báo cáo |
| HOTA chính thức (TrackEval) xác nhận tracker v2: KITTI held-out Car HOTA 0.669 (ByteTrack 0.636), Pedestrian 0.475 (0.424) | |
| Điểm yếu đã đo (BDD val @960): đêm car AP 0.447 (ngày 0.542); cao tốc motorcycle 0.089; recall motorcycle box ≥ 64 px chỉ 0.53 | cảnh báo xe máy ban đêm/cao tốc cần fail-closed |

## Có gì mới ở v2 (2026-10-08) — dùng gói 08, bỏ gói 07
| Thay đổi | Số đo (bằng chứng trong `reports/`, protocol `protocol/tracking_protocol_v2.json`) |
|---|---|
| Detector **yolov8s @ imgsz 960** (thay yolov10s @640) | BDD val mAP50-95 0.320 (yolov10s 0.297, yolov8s@640 0.299); p50 5.9 ms |
| Tracker **BoT-SORT** (thay ByteTrack), FP16 | KITTI held-out 0011–0020 (lọc chuẩn KITTI): IDF1 **0.717**, MOTA 0.639 (ByteTrack@640: 0.707 / 0.598); bản cũ dùng model seg chỉ đạt IDF1 0.382 |
| **Mask** từ yolov8s-seg fine-tune @960, gắn vào box của detector (IoU ≥ 0.5, cùng class; không khớp → null) | BDD ins_seg val mask mAP50-95 **0.254** (bản cũ 0.157); KITTI 0000: 87 % box pedestrian có mask |
| **vehicle_type theo track** (bỏ phiếu theo `track_id`, null tới khi có quyết định) | nhãn ổn định: 2 lần đổi nhãn trong cả seq KITTI 0000 |
| Pipeline song song đủ (object+mask+lane+depth+vehicle_type), live 10 FPS KITTI | e2e p50 **34 ms**, p95 47 ms, bỏ 4/154 frame (RTX 5060 Ti, PROVISIONAL) |
Mặc định của mọi CLI đã theo protocol v2 (imgsz 960, conf 0.25, BoT-SORT, FP16, `--vt-mode track`) → chỉ cần đổi model trong lệnh (mục 4).

## 0. Tóm tắt 30 giây
- Phần **Object** (YOLOv8s @960 + BoT-SORT + mask + loại thân xe) và **Lane** (CLRNet-R18, dự phòng UFLD-R18) **chạy được ngay**, offline hoặc
  **song song real-time** cùng Depth Anything V2, xuất JSONL theo contract, đã kiểm trên dữ liệu thật.
- Có sẵn: chuyển lane từ pixel sang **mặt đường (mét)** theo thông số camera, **profile camera KITTI** (21 sequence, từ calib chính thức),
  **chỗ cắm fusion** (`--fusion-hook`) để code của Khang chạy trong cùng vòng lặp real-time.
- **Việc của Khang:** viết hàm fusion (depth trong box → khoảng cách → lọc theo track → TTC → quan hệ làn → mức cảnh báo), điền size prior
  có nguồn, chạy gate role `khang`. Các hàm nền đã có trong `src/adas_baselines` (bảng ở mục 5).

## 1. Gửi những gì, lấy ở đâu
| Thứ | Ở đâu | Dùng để |
|---|---|---|
| Code + tài liệu (nhánh) | GitHub https://github.com/quanntm1206/FA26AI71-vision-adas/tree/khang/pipeline-handoff-20261007 | `git clone` / `git pull` — làm việc, commit trên nhánh này hoặc nhánh con |
| Gói đầy đủ (zip, có weights) | Drive thư mục `ADAS/upload_packages/` (https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB) · GitHub Release https://github.com/quanntm1206/FA26AI71-vision-adas/releases/tag/khang-pipeline-v2.2-20261009 | giải nén là chạy được, không cần git |
| `.sha256.json` đi kèm zip | cùng chỗ | kiểm file tải về không hỏng |

### Trong zip `10_KHANG_PIPELINE_V22.zip`
| Đường dẫn | Nội dung |
|---|---|
| `README.md`, `AGENTS.md` | file này + hướng dẫn cho agent (Cursor/Claude/Codex) trên máy Khang |
| `repo/` | toàn bộ repo tại commit trên (= nhánh GitHub) |
| `models/yolov8s_best.pt` + `result_yolov8s_seed17.json` | detector BDD100K 10 class (dùng ở imgsz 960: mAP50-95 0.320 val BDD) |
| `models/yolov8s-seg_best.pt` + `result_yolov8s-seg_ft960_seed17.json` | model mask (fine-tune @960, mask mAP 0.254) → `--mask-result` |
| `models/yolo11s-cls-{car,truck}_best.pt` + result JSON | classifier loại thân xe (top-1 val 0.910 / 0.947) |
| `models/lane_onnx/clrnet-r18.onnx`, `ufld-r18.onnx` | lane ONNX (CULane F1 0.806 / dự phòng), sha256 khớp `quan_provides/lane_roles.json` |
| `camera_profiles/kitti_tracking/0000.json … 0020.json` | profile camera KITTI Tracking (fx, fy, cx, cy từ P2; cao 1.65 m) |
| `samples/kitti_0000/parallel_v22_live10fps/` | output thật `parallel_perception.py` v2.2 (track có mask + vehicle_type, lane, lane_ground, **corridor_frames**, report) |
| `samples/a73_124656/` | A73 (cao tốc VN, 1500 frame 10 FPS): track + lane + corridor JSONL (không có video: ảnh có mặt người/biển số) |
| `camera_profiles/a73/` | profile A73 15 session (+ `.calibration.json`: pitch/yaw tự hiệu chỉnh, `lane_width_prior_m`) |
| `reports/` | gate 3 máy (`OVERALL READY`), tracking v2 held-out, so sánh 640/960, seg val, latency, silver eval loại xe, `corridor/` (mất vạch, ROI mode, yaw) |

Không có ảnh/video dataset trong gói (license BDD100K/KITTI/CULane): Khang tự lấy KITTI/BDD từ Drive `ADAS` (xem `DATA_LOCATIONS.md`).

### Model nào cắm vào đâu (một bộ duy nhất, đã ghép sẵn — máy đọc được: `models/MODELS.json`)
| Vai trò | File trong zip | Tham số CLI | Ghép với | Ghi chú |
|---|---|---|---|---|
| Detector + tracking (box, `track_id`) | `result_yolov8s_seed17.json` (+ `yolov8s_best.pt`) | `--det-result` | mọi thứ bên dưới | model **detect**; chạy imgsz 960, BoT-SORT, FP16 (mặc định) |
| Mask cho box | `result_yolov8s-seg_ft960_seed17.json` (+ `yolov8s-seg_best.pt`) | `--mask-result` | chỉ đi cùng detector **detect** ở trên | không dùng làm detector; mask gắn vào box theo IoU ≥ 0.5 cùng class |
| Loại thân xe (car) | `result_yolo11s-cls-car_seed17.json` | `--vt-car-result` | luôn đi cặp với truck | chỉ cho box `car` |
| Loại thân xe (truck) | `result_yolo11s-cls-truck_seed17.json` | `--vt-truck-result` | luôn đi cặp với car | chỉ cho box `truck` |
| Lane chính / dự phòng | `lane_onnx/clrnet-r18.onnx`, `ufld-r18.onnx` | `--lane-roles … --onnx-dir models/lane_onnx` | độc lập với object | tự fallback sang UFLD nếu CLRNet lỗi/sai sha |
| Camera | `camera_profiles/kitti_tracking/<seq>.json` | `--camera` | đúng sequence KITTI đang chạy | BDD không có calib → bỏ `--camera` |

**Không có trong gói (cố ý):** yolov10s, yolo11s, yolo11s-seg, yolov8s-seg bản v1 — đã train và qua gate nhưng **không dùng** cho pipeline
(lý do + số đo trong `protocol/tracking_protocol_v2.json`, `reports/`). Đừng trộn: model `-seg` làm detector làm tracking kém hẳn (KITTI IDF1 0.446
so với 0.813); muốn thử detector khác thì chỉ đổi `--det-result`, giữ nguyên các dòng còn lại.

## 2. Trạng thái từng phần
| Phần | Trạng thái | Bằng chứng |
|---|---|---|
| Detector (5 model đã train: yolov10s, yolo11s, yolov8s + 2 bản seg) | ✅ 3 máy `OVERALL READY` | chọn yolov8s @960 (protocol tracking v2) |
| Mask (yolov8s-seg fine-tune @960 gắn vào box detector) | ✅ | BDD ins_seg val mask mAP 0.254 |
| Tracking BoT-SORT (config Ultralytics đóng băng, sha trong manifest) | ✅ TRK-01 v2 PASS | KITTI held-out IDF1 0.717, MOTA 0.639 |
| Loại thân xe | ✅ | car silver 0.853 ở 89 % box giữ lại; null = không chắc |
| Lane CLRNet/UFLD | ✅ trên CULane | 1000 ảnh CULane: số lane khớp decoder chính thức 100 %, lệch TB 0.017 px |
| Lane → mặt đường | ✅ | KITTI 0000: làn hợp lệ rộng ~3 m; frame không đủ 2 biên → fail-closed có reason |
| Chạy song song real-time + hook | ✅ | `parallel_perception.py`, report schema `object-rv2-parallel-v3` |
| Depth runtime | ✅ có trong runner (Depth Anything V2 Metric Outdoor Small) | Khang đánh giá/đổi model nếu cần |
| **Fusion → TTC → cảnh báo** | ❌ **việc của Khang** | gate `--role khang` (DEP-01, FUS-01..03) |
| Latency chính thức | ⏳ đo trên RTX 4060 laptop (RT-01, INT-01) | số đo máy khác = PROVISIONAL |

## 3. Cài đặt (một lần)
Windows: `repo\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1 -SetupOnly -Author Khang`
Linux/WSL: `bash "repo/Phân chia/Integration_Triet_Khang/machine/run_machine.sh" --setup-only --author Khang`
→ venv Python 3.11 + đúng version package; phải thấy `ENV PASS`. Sau đó `<venv python> -m pip install -e repo --no-deps`
(để `import adas_baselines` dùng được trong code fusion).

## 4. Chạy
```
R=repo/Phân chia/Integration_Triet_Khang ; M=models
# a) offline, xem kết quả + overlay
python "$R/runtime/perception_runtime.py" --images <KITTI>/training/image_02/0000 --out-dir out_offline \
  --det-result $M/result_yolov8s_seed17.json --mask-result $M/result_yolov8s-seg_ft960_seed17.json \
  --vt-car-result $M/result_yolo11s-cls-car_seed17.json --vt-truck-result $M/result_yolo11s-cls-truck_seed17.json \
  --lane-roles "$R/quan_provides/lane_roles.json" --onnx-dir $M/lane_onnx --overlay
# b) song song real-time + fusion của Khang
python "$R/runtime/parallel_perception.py" --images <KITTI>/training/image_02/0000 --out-dir out_par \
  --det-result $M/result_yolov8s_seed17.json --mask-result $M/result_yolov8s-seg_ft960_seed17.json \
  --vt-car-result ... --vt-truck-result ... --lane-roles ... --onnx-dir $M/lane_onnx \
  --camera camera_profiles/kitti_tracking/0000.json --every depth=3 --source-fps 10 --fusion-hook <module>:hook
```
**Đánh giá đúng điều kiện real-time trên KITTI: `--source-fps 10`** (nhịp thật của KITTI). Đo trên máy Quân (RTX 5060 Ti, PROVISIONAL), pipeline v2 đủ
thành phần: 150/154 frame được xử lý, 4 bị bỏ, e2e p50 34 ms / p95 47 ms, 2 frame degraded. `--source-fps 0` = xử lý mọi frame càng nhanh càng tốt
(hàng đợi dồn → nhiều frame bị đánh STALE; chỉ dùng để đo throughput). `--source-fps 10` (KITTI) / `30` (camera) = mô phỏng camera thật: frame đến
khi còn bận sẽ bị **bỏ** (đúng hành vi an toàn: dữ liệu cũ không được dùng để cảnh báo). Video: `--video file.mp4` thay `--images`.
Chi tiết tham số/output: `repo/Phân chia/Integration_Triet_Khang/runtime/README.md`.

## 5. Khang làm tiếp (thứ tự đề xuất)
| Bước | Việc | Dùng hàm có sẵn | Kiểm |
|---|---|---|---|
| 1 | Hàm `hook(frame, track_row, lane_row, lane_ground, depth, ages_ms)` (mẫu: `runtime/example_fusion_hook.py`) | — | chạy (b) không có `FUSION_HOOK_ERROR` |
| 2 | Khoảng cách từ depth trong box/vùng lõi box (scale box từ ảnh gốc sang kích thước depth map!) | `adas_baselines.depth.metrics.object_distance_median` | |
| 3 | Cue kích thước (size prior có nguồn, `vehicle_type` nếu có) + cue điểm chạm mặt đường (`lane_ground.detection_ground_contact`) | `depth.geometric.estimate_size_range`, `estimate_ground_contact_range` | FUS-01 |
| 4 | Trộn cue + lọc theo track (một filter mỗi `track_id`) | `fuse_range_cues`, `GeometricRangeFilter` | |
| 5 | TTC + quan hệ làn + mức cảnh báo | `depth.ttc.estimate_ttc`, `lane.relation.classify_track_lane_relation`, `depth.ttc.classify_warning` | |
| 6 | Ghi `track_range_risk_v1` (hook trả về list row) | contract `contracts/track_range_risk_v1.schema.json` | FUS-02 |
| 7 | Đánh giá khoảng cách: KITTI Tracking `label_02` có vị trí 3D (cột location x,y,z, toạ độ camera) → GT khoảng cách để tự kiểm; bản nộp FUS-03 theo `contracts/distance_eval_v1.schema.json` | | FUS-03 |
| 8 | Nộp: `gates/gate_handoff.py --role khang` → dán dòng `OVERALL` | | READY |
Chi tiết REQ: `REQUIREMENTS.md`; giao diện hàm: `interfaces/INTERFACES.md`; size prior / vehicle_type: `KHANG_DEPTH_INTEGRATION.md`.

## 6. Giới hạn đã đo (đọc trước khi tin vào cảnh báo)
- Lane chỉ được kiểm trên CULane. Trên KITTI 0000 CLRNet báo cả **lane ego giả** trên đường không kẻ vạch → khi chưa tự kiểm trên video của nhóm,
  không phát cảnh báo dựa vào quan hệ làn; thiếu lane/không hợp lệ → `in_ego_path` = UNKNOWN → fail-closed.
- **BDD100K không có calib camera theo từng video** → không có lane trên mặt đường / cue điểm chạm cho BDD trừ khi tự calibrate; chỉ dùng depth + size.
  KITTI có calib chính thức (profile trong gói). Khoảng cách tính **từ camera** (offset tới tâm xe = 0).
- `vehicle_type = null` = không chắc (box < 48 px hoặc conf thấp) → dùng prior theo class.
- Số FPS/latency đo trên máy Quân khi GPU đang train job khác → không phải kết quả latency.

## 7. Liên hệ / quy tắc
Không sửa `protocol/*.json`, `contracts/*`, file đóng băng (cần đổi → báo Quân). Lỗi/thiếu trường ở output Object/Lane: gửi Quân kèm `run_manifest.json`.
