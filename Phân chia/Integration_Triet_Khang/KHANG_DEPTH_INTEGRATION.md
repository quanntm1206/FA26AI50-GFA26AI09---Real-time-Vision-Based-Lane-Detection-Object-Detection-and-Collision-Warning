# KHANG_DEPTH_INTEGRATION.md — hướng dẫn cho agent trên máy Khang (Depth + TTC + Fusion)

**Prototype 1 (Object + Lane chạy được ngay, 2026-10-07): đọc `KHANG_PROTOTYPE_QUICKSTART.md` / gói `06_KHANG_OBJECT_LANE_PROTOTYPE.zip`.**

Đọc file này trước, rồi `README.md`, `REQUIREMENTS.md` (mục DEP / FUS / INT), `interfaces/INTERFACES.md`.
Không sửa `protocol/*.json`, `contracts/*` (cần đổi thì báo Quân). Không bao giờ báo "xong" khi gate chưa chạy; dán dòng `OVERALL` vào báo cáo.

## 1. Mục tiêu
Từ output của phần Object (Triết/Quân) — detection + track + mask + **loại thân xe** — Khang tính khoảng cách tới từng track
(depth + kích thước xe + điểm chạm mặt đường), lọc theo thời gian, TTC và mức rủi ro, rồi nộp bài theo role `khang`.

## 2. Phần Object giao cho Khang (đã có)
| Thứ | Ở đâu | Ghi chú |
|---|---|---|
| Contract track mỗi frame | `contracts/track_frame_v1.schema.json` | bbox ảnh gốc, `contact_point_px` (giữa mép dưới box), `mask` polygon (model seg) hoặc null, `track_id` ByteTrack |
| **`vehicle_type`** (mới, tuỳ chọn) | trường của từng detection `car`/`truck` | `{"label", "confidence", "model_id"}` hoặc `null` (= không chắc → dùng prior theo class). Nhãn xe con: `low` (sedan/hatchback/sports…), `tall` (SUV/MPV/crossover), `pickup`, `minibus_van`; nhãn xe tải: `pickup`, `work_van`, `heavy_truck` (xe tải thùng + đầu kéo, nhìn từ sau gần như cùng kích thước) |
| Detector đã train (máy yếu) | Drive `ADAS/results/machine_1_light_20261006/` | yolov10s trên pack BDD v2 (đủ 10 class): mAP50-95 0.297; gate máy yếu READY |
| Classifier loại xe v2 | Drive `ADAS/results/vehicle_type_v2_20261006/` (best.pt + result JSON) | `protocol/vehicle_type_protocol_v1.json`; số liệu ở mục 6 |
| Mask gắn từ yolov8s-seg lên track yolov8s (protocol v2) | `machine/mask_attach.py` + `--mask-result` trên `track_tools export` / `perception_runtime` / `parallel_perception` (worker `mask`) | cùng nhãn BDD + IoU≥0.5 greedy; không khớp → `mask` null / `mask_source` none |
| Xuất track kèm loại xe | `machine/track_tools.py export ... --vt-car-result <result_yolo11s-cls-car_seed17.json> --vt-truck-result <..._truck_...>` | ngưỡng dùng: `protocol/vehicle_type_inference_v1.json` |
| Track mẫu | `khang_samples/` trong gói zip | KITTI Tracking seq 0000, yolov10s + loại xe |

## 3. Việc Khang phải làm (REQ trong `REQUIREMENTS.md`)
1. **DEP-01** — `depth/depth_frames.jsonl` theo `contracts/depth_frame_v1.schema.json` (Depth Anything V2 Metric Outdoor Small, metric m).
2. **FUS-01** — điền `fusion/size_prior_v1.json` từ `contracts/size_prior_v1.template.json`:
   - `classes` (car, truck, bus, person, bicycle, motorcycle) **và** `vehicle_types` (6 nhóm: low, tall, pickup, minibus_van, work_van, heavy_truck). Mỗi mục: L/W/H/sigma (m) > 0,
     `citation` có URL nguồn kiểm được (thống kê box 3D nuScenes/KITTI, hoặc dữ liệu kích thước xe đã công bố). Không tune trên tập CARLA dùng cho FUS-03.
3. **FUS-02** — `fusion/track_range_risk.jsonl` theo `contracts/track_range_risk_v1.schema.json`, luật fail-closed (REQUIREMENTS.md).
   Cue `size`: ghi `prior` = `"vehicle_types.<label>"` khi detection có `vehicle_type`, ngược lại `"classes.<class>"`.
4. **FUS-03** — `fusion/distance_eval.json` trên CARLA: ablation bắt buộc mask_median / box_core_median / box_full_median / fused.
   **Thêm (khuyến nghị):** MAE của cue size khi dùng prior theo class so với prior theo loại xe, trên cùng tập.
5. **INT-01/02** — chạy song song cấu hình D trên máy RTX 4060 chung (`object_rv2/parallel_pipeline/parallel_runner.py`).

## 4. Cách dùng `vehicle_type` trong cue kích thước (đề xuất)
```
if det.vehicle_type is not None:
    p, c = size_prior.vehicle_types[det.vehicle_type.label], det.vehicle_type.confidence
    prior_dim  = c * p.dim + (1 - c) * size_prior.classes[det.broad_class].dim        # trộn theo độ tin cậy
    prior_sigma = sqrt(c * p.sigma**2 + (1 - c) * size_prior.classes[...].sigma**2)   # không bao giờ nhỏ hơn sigma theo loại
else:
    prior = size_prior.classes[det.broad_class]                                         # như cũ
range_from_size = f_px * prior_dim / box_dim_px      # dùng CHIỀU RỘNG khi nhìn từ sau/trước; chiều cao kém tin khi box bị cắt
```
Đưa vào `adas_baselines.depth.geometric.estimate_size_range` (đã có) rồi `fuse_range_cues` cùng depth + ground-contact.
`vehicle_type` = null là bình thường (box nhỏ, ban đêm, không chắc) — không được đoán thay.

**Track-level voting (mặc định, `--vt-mode track`):** mỗi `track_id` được classify frame đầu và tối đa mỗi 5 lần xuất hiện; dừng khi 3 quyết định non-null cùng nhãn. Giá trị ghi ra = nhãn có tổng confidence lớn nhất (confidence = trung bình của nhãn đó); chưa có quyết định → `null`. Đổi nhãn detector car↔truck thì reset vote; track không thấy 60 frame thì quên. `--vt-mode frame` = classify từng frame như trước. Contract field vẫn chỉ `label` / `confidence` / `model_id`.



## 4b. Cách dùng `two_wheelers` (nhóm rider + xe hai bánh) — 2026-10-08

Contract `track_frame_v1` (v1.1) có thể kèm mảng tuỳ chọn `two_wheelers[]` (xem `contracts/class_mapping_v2.json`). Mỗi phần tử là **một đơn vị** rider+motorcycle/bicycle (hoặc xe đỗ / rider thiếu xe):

| Trường | Dùng cho fusion |
|---|---|
| `bbox_xyxy_px` | box hợp (union) — IoU / che khuất |
| `contact_point_px` | **điểm chạm mặt đường của VEHICLE** nếu có, không phải rider; thiếu vehicle thì đáy union |
| `subtype` | `motorcycle` / `bicycle` / `unknown` — **gợi ý prior**; trên xe máy VN nhãn BDD `bicycle` hay sai → ưu tiên prior scooter/motorcycle khi không chắc |
| `ridden` | chọn `two_wheeler_units.motorcycle_ridden` vs `motorcycle_parked` (tương tự bicycle_*) trong `size_prior_v1` |
| `track_id` / `group_id` | range/TTC **theo unit**, không tính hai lần cho rider và xe |
| `member_indices` | chỉ số vào `detections[]` (vẫn giữ broad_class v1 trên từng detection) |

Bật/tắt khi xuất: `track_tools export --two-wheeler on|off` (mặc định **on**); runtime: `--two-wheeler on|off`. Ghi vào `run_manifest.json` / `tracking_metrics.json` field `two_wheeler`.

Size prior: điền `contracts/size_prior_v1.template.json` → `two_wheeler_units` (`motorcycle_ridden`, `motorcycle_parked`, `bicycle_ridden`, `bicycle_parked`). Cue size cho unit: dùng prior unit, không cộng rider+xe.



## Ego corridor (corridor_frame_v1)

Sequential (`perception_runtime.py --camera-profile`) and parallel (`parallel_perception.py --camera`)
can emit `corridor_frames.jsonl` / `parallel/corridor_frames.jsonl` when det + lane + camera are all set
(`--corridor on`, default). Each row is `corridor_frame_v1`:

- `corridor.source` / `confidence` / `width_m` / `width_source` / `centerline_coeffs` / `adjacent_*` / `age_ms`
- `polygons_ground_m.ego` (+ optional `adj_left` / `adj_right`)
- `assignments[]` with `bin` ∈ {ego, adj_left, adj_right, watch, outside, unknown}, lateral/longitudinal, straddling
- optional top-level `horizon` `{offset_deg, n_window, updated, source}` — object-based pitch offset (Hoiem et al. 2006): matches car box-height range to ground-contact range so sloped roads do not push objects too far. It corrects **only** object contact projection (`assignments` `longitudinal_m` / `lateral_m`); lane_ground and corridor geometry keep the static camera pitch. KITTI held-out (0011-0020, yolov8s v2 boxes matched to GT, |lateral| < 6 m, 5-80 m): flat-ground over-range (>20% too far, the unsafe direction) fell from 28.8% to 5.2%, under-range (>20% too near: earlier / more false warnings) rose from 1.6% to 23%, p90 |error| 0.435 -> 0.411; seq 0017 stays +40%: it has no cars (782 pedestrians, 101 cyclists, so the estimator never runs) and the pedestrians stand on a raised plaza/sidewalk (GT camera-to-feet height 1.08 m vs camera height 1.65 m) -> the flat-road contact cue puts people on sidewalks/curbs too FAR; for pedestrians/cyclists prefer the size and depth cues, or down-weight the contact cue. A73: offset +0.3 / +0.7 deg, agreeing with the lane-based pitch calibration. Cost 0.05 ms/frame. Evidence `E:/FA26AI71_Quan/artifacts/object/corridor_v1/kitti_horizon_heldout.json`. Khang may reuse `frame["corridor"]["horizon"]["offset_deg"]` for the ground-contact range cue. Flag `--horizon objects|off` (default objects).

Fusion hook (`frame_info["corridor"]`) rule:

- **TTC** for `bin == ego`
- **TTC + cut-in watch** for `adj_*` and `straddling`
- **watch** = VRU / predicted entry into the corridor
- `source` in {`virtual`} or adjacent `assumed` are **not measured** → degrade; never escalate warnings on them alone

`--roi-mode skip-extras` skips vehicle_type for tracks whose previous-frame bin was `outside`.

How the corridor behaves (`runtime/ego_corridor.py`):

- `detected`: CLRNet ego boundaries valid -> width / centre line (quadratic, x 5-40 m) measured, EMA 0.3, outliers
  (width outside 2.5-4.5 m, jump > 0.5 m/frame) rejected. Adjacent lane = an extra CLRNet line one lane-width beyond
  the ego boundary (3 lanes A|B|C: in A only B is checked, in B both, in C only B); no such line -> `none`.
- `held` (lanes lost <= 2 s): last shape kept, confidence 0.9 -> 0.3.
- `virtual` (> 2 s, or never seen): straight lane at the session-median offset/heading and width (cold start: camera
  profile sidecar `lane_width_prior_m`, else 3.5 m), adjacent `assumed`, confidence 0.2.
- Confidences are halved when the camera profile has `calibration_valid: false` (all A73 profiles today).
- Only road users get a bin (traffic signs/lights are skipped). Objects are binned up to 150 m (confidence x0.5 beyond
  80 m). A contact point above the horizon -> `unknown` (`NO_GROUND_CONTACT`), or `outside` (`FAR_BY_SIZE`) when the
  box height proves > 150 m. `watch` = VRU within one more lane-width (x <= 40 m) or any object whose lateral velocity
  predicts entry into ego/adjacent within 2 s.
- The corridor is only as good as the camera profile: A73 yaw was self-calibrated on 2026-10-09 (was 0, real
  2.4-4.3 deg -> ~2.5 m lateral error at 40 m). Height 1.5 m is still an estimate (+-7 % on all metres).

Evidence (2026-10-09, scripts `machine/exp/corridor_*.py`, results in
`E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/corridor_v1` and `E:/FA26AI71_Quan/artifacts/object/corridor_v1`):

| Question | Data | Result | Decision |
|---|---|---|---|
| Lanes lost: corridor error (ego boundary at 20 m, median / p90) | A73, 4 x 300 s @10 fps, CLRNet, lanes hidden 0.5-5 s | hold_shape 0.5 s 0.08/0.21 m, 2 s 0.18/0.48 m; virtual median pose 0.21/0.54 m at any age; IMU-yaw propagation 2 s 0.28/0.68 m; straight 2 s 0.23/0.61 m | hold 2 s, then virtual median pose; IMU propagation not used |
| Crop the detector input to the corridor? | KITTI tracking 0000-0010 (8694 GT), yolov8s | recall inside corridor+watch: full 0.932, crop@960 0.915, crop@640 0.891; VRU 0.616 / 0.594 / 0.518; det ms p50 7.0 / 5.9 / 5.7 | crop rejected (rule: lose <= 0.5 pt): detection always full frame |
| `skip-extras` saving | A73 1500 frames, yolov8s + vehicle_type | object ms p50 14.83 (tag) vs 14.90; vehicle_type differs on 2.5 % of rows | default `tag` |
| Corridor cost | A73 replay | 0.73 ms p50 / 0.83 ms p95 per frame (CPU) | within the 1 ms budget |
| Per-frame camera pitch from the phone gravity sensor (`<session>_pitch_series.csv`) instead of the static profile pitch? | A73 4 x 300 s, CLRNet ego width at 10 m and parallelism w25/w10 | static: width IQR 0.20-0.22 m, \|w25/w10-1\| median 0.02-0.04; per-frame: 0.49-0.53 m, 0.07-0.13 (2 s median smoothing does not help) | keep the static profile pitch; the gravity reading moves with acceleration/braking |

### Detector `bus` on Vietnamese roads (2026-10-09, `E:/FA26AI71_Quan/artifacts/object/corridor_v1/bus_van_probe/`)
48 random A73 `bus` boxes (height >= 48 px), checked by eye: 26 real buses, **12 vans of 9-16 seats** (Ford Transit,
Hyundai Solati, ~2.4-2.8 m tall), **10 trucks**. The car vehicle-type head cannot fix this: it outputs `minibus_van` for big
buses too (p = 1.0 on city buses). For size-based range, a too-tall prior makes the object look FARTHER than it is (unsafe);
so for `bus` use a conservative (low) height prior, e.g. the van height, and a wide sigma, until the detector is fine-tuned
on Vietnamese data. Vans labelled `car` + `vehicle_type: minibus_van` should use the `minibus_van` prior.

## 5. Kiểm và nộp
```bash
python gates/gate_env.py --out <sub>/env/gate_env.json
python gates/gate_handoff.py --role khang --submission <sub> --out <sub>.gate_report.json
```
Bài mẫu đúng format: `gates/fixtures/example_pass/khang/` (số giả, không trích vào báo cáo). Môi trường: `env/requirements-integration.txt`.

## 6. Classifier loại xe v2 — số liệu và giới hạn (2026-10-06)
| Head | Val (mẫu xe chưa thấy) | BDD silver (AI gán nhãn) | Ngưỡng dùng (`protocol/vehicle_type_inference_v1.json`) |
|---|---|---|---|
| xe con | top-1 0.907 | 0.810 (v1: 0.448); đêm 0.683 | box ≥ 48 px, conf ≥ 0.7 → 0.853, giữ 89 % |
| xe tải | top-1 0.947 | 0.785 sau gộp `heavy_truck` | box ≥ 48 px, conf ≥ 0.6 → 0.85, giữ 65 % |
Silver đã được người duyệt 50 mẫu: khớp 49/50 (0.98, CI 95 % từ 0.90); vẫn dùng để chọn ngưỡng → hơi lạc quan. Track mẫu KITTI 0000: 45 % box xe con có `vehicle_type`.
Chi tiết, giới hạn: `dataset/VEHICLE_TYPE.md`.

## 7. Dữ liệu
Data ở máy Quân / Google Drive folder `ADAS`: đọc `ADAS/DATA_LOCATIONS.md`. KITTI Depth / Object / Tracking, CCD nằm trên Drive.

## 8. Gói `05_KHANG_DEPTH_INTEGRATION.zip` (Drive `ADAS/upload_packages/`)
```
KHANG_DEPTH_INTEGRATION.md            # file này
Integration_Triet_Khang/              # code + contract + gate (nhánh object/machines-light-medium-heavy-20261003)
models/                               # mỗi model: <model>_best.pt + result JSON (sha256 trong JSON được kiểm khi load)
  yolov10s_best.pt, result_yolov10s_seed17.json
  yolo11s-cls-car_best.pt, result_yolo11s-cls-car_seed17.json
  yolo11s-cls-truck_best.pt, result_yolo11s-cls-truck_seed17.json
khang_samples/kitti_0000_yolov10s/    # track_frames.jsonl (154 frame, có vehicle_type) + bytetrack.yaml
reports/                              # gate report máy yếu (READY), silver_eval.json
```
Tạo track trên dữ liệu khác (trong venv cài từ `env/requirements-integration.txt`):
```bash
cd Integration_Triet_Khang/machine
python track_tools.py export --result ../../models/result_yolov10s_seed17.json --images <thư mục frame> \
  --sequence-id <id> --fps 10 --out <out>/track_frames.jsonl \
  --vt-car-result ../../models/result_yolo11s-cls-car_seed17.json --vt-truck-result ../../models/result_yolo11s-cls-truck_seed17.json
```
`best.pt` được tìm ở đường dẫn ghi trong result JSON, không có thì tìm `<model>_best.pt` cạnh JSON; sha256 sai → dừng.
