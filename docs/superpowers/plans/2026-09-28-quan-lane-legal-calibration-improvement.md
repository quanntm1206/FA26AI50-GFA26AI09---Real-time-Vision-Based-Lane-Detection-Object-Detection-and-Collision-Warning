# Kế hoạch nâng điểm vạch liền/đứt, legal semantics và physical calibration

> **Ngày:** 2026-09-28  
> **Owner:** Quân  
> **Phạm vi:** nâng `solid/dashed + legal semantics` từ `5.0/10` và `physical calibration` từ `3.5/10`, không phá model freeze hiện tại, không tune bằng test, không tạo metric giả.

## 1. Mục tiêu nghiên cứu

### RQ-L: Vạch liền/đứt và legal semantics

Với frozen lane geometry hiện có, phương pháp nhẹ nào có thể phân loại `solid|dashed|unknown`, màu, multiplicity, ego-side và direction role trên đường Việt Nam với:

- macro-F1 và per-class recall có ground truth người duyệt;
- calibration/abstention đủ để không phát legal warning sai;
- temporal stability phù hợp runtime A73;
- không làm suy giảm lane geometry đã freeze.

### RQ-C: Physical calibration

Với Samsung A73, camera mount và pipeline IPM hiện có, quy trình calibration nào đủ để:

- pin intrinsic/extrinsic theo đúng camera, resolution, rotation và crop;
- đo được sai số reprojection và sai số metric ngoài đời;
- phát hiện remount/pitch/road-plane drift;
- chỉ hiển số centimet khi P95 uncertainty nằm trong gate `<=10 cm`.

## 2. Tài nguyên đã có

### 2.1 Legal semantics

- Candidate pool tồn tại tại `E:\Đồ án\data\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening`.
- Machine provisional report có `1,000` ảnh, split dự kiến `700/150/150`.
- Machine tiers: `high=56`, `medium=105`, `low=774`, `unresolved=65`.
- Training-eligible machine subset: `161` ảnh (`136/18/7`).
- Sau strict audit chỉ còn `20` training rows; không đủ để train một semantic head đáng tin cậy.
- Frozen CLRNet/UFLD/LaneATT geometry, RTX 5060 Ti 16 GB và CULane artifacts đã có.
- Tooling đã có:
  - `scripts/prepare_cvat_lane_legal.py`
  - `scripts/cvat_lane_legal_sync.py`
  - `scripts/convert_cvat_lane_legal.py`
  - `scripts/evaluate_lane_legal_agreement.py`
  - `scripts/validate_lane_legal_release.py`
  - `scripts/fuse_lane_machine_annotations.py`
  - `src/adas_baselines/lane/legal.py`
  - `configs/lane/legal_intrusion_carla.yaml`

### 2.2 Calibration

- `scripts/calibrate_a73_camera.py` đã hỗ trợ checkerboard, square size theo mét, minimum views, per-view reprojection error, maximum-error gate và profile checksum.
- Gate hiện hành: minimum `8` views; maximum mean reprojection error mặc định `1.0 px`.
- Có camera-contract probe/extractor, profile import, checksum tamper rejection và Android unit tests.
- Có RTX 5060 Ti; không cần paid API/key.
- A73 hiện chưa xuất hiện trong ADB.

## 3. Tài nguyên chưa xác minh hoặc chưa có

| Tài nguyên | Trạng thái | Cách xử lý |
|---|---|---|
| A73 kết nối ADB và RSA accepted | Thiếu | Bắt buộc từ Phase C1 |
| Checkerboard in đúng kích thước, gắn trên mặt phẳng cứng | Chưa xác minh | Chuẩn bị trước C1; đo square size bằng thước thật |
| Rigid phone mount, không rung/xê dịch | Chưa xác minh | Bắt buộc từ C2 |
| Thước dây/laser, phấn/băng dính, bubble level | Chưa xác minh | Low-cost acquisition trước C2 |
| Khu vực phẳng, an toàn, không có giao thông | Chưa xác minh | Cần cho ground-control benchmark C2 |
| Annotator thứ hai độc lập | Chưa xác minh | Nếu thiếu, L1 chỉ được gắn `provisional` |
| Adjudicator thứ ba | Chưa xác minh | Chỉ bắt buộc trước legal release L4 |
| Human-approved solid/dashed validation/test | Thiếu | Tạo trong L1–L3 |
| Physical ground-truth lane offsets | Thiếu | Tạo trong C2 |

## 4. Research-gap ledger

| Gap | Trạng thái | Quyết định |
|---|---|---|
| Heuristic hay neural classifier tốt hơn với dữ liệu hiện tại? | Confirmed constraint | Chỉ 20 strict-audited rows: không train neural head ngay. Dùng heuristic làm H0 và thu ground truth trước. |
| Frame classifier hay temporal classifier? | Confirmed | Solid/dashed là pattern theo chiều dài/thời gian; đánh giá frame-only và temporal aggregation riêng. |
| Checkerboard hay ChArUco? | Contested, không decision-critical ngay | Dùng checkerboard vì tool hiện có. Chỉ thêm ChArUco nếu detection coverage thấp hoặc partial-view là blocker. |
| Reprojection error có đủ chứng minh centimet accuracy? | Refuted | Không. Phải có ground-control metric benchmark và repeated-mount test. |
| BDD100K attributes có thể thay Vietnam legal labels? | Refuted | Có thể pretrain color/style, nhưng không có ego-side/crossing semantics đủ cho QCVN. |
| Có nên thay frozen lane geometry model? | Confirmed no | Không trong roadmap này. Semantic head/sidecar không được thay model freeze. |
| Số label tối thiểu để train semantic head? | Unknown theo class balance | Chỉ train khi mỗi primary class có >=100 train và >=30 val/test approved instances; nếu không, giữ rule/unknown. |
| A73 có giữ intrinsics khi autofocus/EIS thay đổi? | Unknown | Capture metadata và test theo actual Camera2 session; profile chỉ hợp lệ cho đúng mode đã đo. |

## 5. Kiến trúc khuyến nghị

```text
Frozen lane polylines
  -> perspective-normalized boundary strips
  -> H0 deterministic style features
       occupancy / run lengths / transitions / periodicity / white-yellow ratio
  -> optional H1 lightweight semantic head after approved labels exist
  -> temporal aggregation + hysteresis
  -> solid | dashed | unknown + confidence
  -> boundary grouping + ego-side + direction role
  -> QCVN rule engine
  -> warning only when calibrated footprint crosses boundary
```

Calibration:

```text
A73 camera contract
  -> intrinsic checkerboard calibration
  -> per-view + held-out reprojection audit
  -> rigid-mount extrinsic / ground-plane calibration
  -> repeated-mount variance
  -> physical ground-control offsets
  -> uncertainty envelope
  -> numeric cm output only inside validated operating domain
```

## 6. Phase L0 — Freeze resource ledger và pilot protocol

**Có thể làm ngay, không cần A73/Triết/Khang.**  
Thời gian: `0.5–1 ngày`.

### Việc làm

1. Tạo machine-readable inventory của candidate pool, machine provisional, strict-audited rows và split/group hashes.
2. Khóa ontology:
   - `style=solid|dashed|unknown`
   - `color=white|yellow|other|unknown`
   - `multiplicity=single|double|unknown`
   - `ego_relation=left_boundary|right_boundary|other`
   - `direction_role=same_direction_separator|opposite_direction_divider|road_edge|unknown`
   - `review_status=pending|approved|rejected`
3. Chọn pilot `100` frame theo scene cluster, weather, lighting, curve, occlusion và paint quality; không chọn chỉ high-confidence frame.
4. Giữ nguyên sealed test; không xem test để sửa heuristic.

### File dự kiến

- Tạo `scripts/build_lane_legal_pilot.py`.
- Tạo `tests/test_build_lane_legal_pilot.py`.
- Tạo `configs/lane/lane_legal_pilot_protocol.json`.
- Artifact: `$env:ADAS_QUAN_ARTIFACT_ROOT\lane_legal\pilot_v1\`; nếu biến chưa được đặt, dùng `artifacts\quan\lane_legal\pilot_v1\` trong repo.

### Gate

- 100 unique frames, hash đầy đủ.
- Không cross-split exact/near duplicate theo các group đã có.
- Selection report ghi phân bố cluster/condition và không dùng test feedback.

## 7. Phase L1 — Human pilot và agreement

**Làm ngay nếu có annotator; nếu chỉ có một người, giữ `provisional`.**  
Thời gian: `2–4 ngày human time`.

### Việc làm

1. Dùng tooling CVAT/XML hiện có; model chỉ pre-annotate geometry, mọi legal attribute ban đầu là `unknown`.
2. Annotator A và B làm độc lập, không xem label của nhau.
3. Chạy `scripts/evaluate_lane_legal_agreement.py`.
4. Adjudicate disagreement về solid/dashed, ego-side, double-line grouping và direction role.
5. Ghi failure taxonomy: worn paint, shadow, curb, road repair, crosswalk, text/arrow, glare, occlusion.

### Command khung

```powershell
$PROJECT_ROOT = (Get-Location).Path
$ARTIFACT_ROOT = if ($env:ADAS_QUAN_ARTIFACT_ROOT) {
  $env:ADAS_QUAN_ARTIFACT_ROOT
} else {
  Join-Path $PROJECT_ROOT "artifacts\quan"
}
if (-not $env:ADAS_LANE_LEGAL_DATA_ROOT) {
  throw "Set ADAS_LANE_LEGAL_DATA_ROOT to the immutable candidate-pool root."
}
$DATA_ROOT = (Resolve-Path -LiteralPath $env:ADAS_LANE_LEGAL_DATA_ROOT).Path
$PILOT_ROOT = Join-Path $ARTIFACT_ROOT "lane_legal\pilot_v1"
$CVAT_ROOT = Join-Path $PILOT_ROOT "cvat"

# prepare_cvat_lane_legal.py intentionally rejects a non-empty output directory.
# Use a new versioned pilot directory instead of overwriting an earlier package.
python scripts/prepare_cvat_lane_legal.py `
  --manifest (Join-Path $PILOT_ROOT "pilot_manifest.jsonl") `
  --data-root $DATA_ROOT `
  --output-root $CVAT_ROOT `
  --seed 20260918 `
  --train-review-ratio 0.20

python scripts/evaluate_lane_legal_agreement.py `
  --primary (Join-Path $PILOT_ROOT "annotator_a.jsonl") `
  --review (Join-Path $PILOT_ROOT "annotator_b.jsonl") `
  --primary-id "annotator_a" `
  --reviewer-id "annotator_b" `
  --report (Join-Path $PILOT_ROOT "agreement.json") `
  --semantic-kappa-threshold 0.80 `
  --geometry-threshold 0.01
```

Command trên khớp CLI hiện tại. Trước khi chạy sau một thay đổi revision, kiểm tra lại `--help` và lưu output vào provenance.

### Gate

- Cohen's kappa mục tiêu `>=0.80` cho color/style/multiplicity/direction role.
- Mean normalized polyline disagreement `<=1%` image diagonal.
- Mọi disagreement có adjudication record.
- Nếu thiếu annotator B: phase pass về tooling nhưng data status vẫn `provisional`, legal score không vượt `6/10`.

## 8. Phase L2 — H0 deterministic + temporal baseline

**Có thể làm với pilot approved, không cần train model mới.**  
Thời gian: `2–3 ngày`.

### Việc làm

1. Tách logic style heuristic khỏi `scripts/fuse_lane_machine_annotations.py` sang module testable:
   - occupancy ratio;
   - run-length distribution;
   - transition count;
   - periodicity/autocorrelation;
   - white/yellow evidence;
   - occlusion/visibility coverage.
2. Trả confidence và `unknown`; không ép binary class.
3. Aggregate theo lane identity trong `0.5–2.0 s` với hysteresis.
4. So sánh frame-only H0 và temporal H0-T trên validation pilot.

### File dự kiến

- Tạo `src/adas_baselines/lane/legal_style.py`.
- Tạo `scripts/evaluate_lane_style.py`.
- Tạo `tests/lane/test_legal_style.py`.
- Tạo `tests/test_evaluate_lane_style.py`.

### Metrics

- macro-F1 và per-class precision/recall;
- unknown coverage;
- expected calibration error hoặc reliability bins;
- style toggle/minute;
- time-to-stable-style;
- false legal-warning rate sau khi ghép rule engine.

### Gate

- Temporal aggregation giảm toggle rate mà không làm tăng legal-warning delay quá budget đã công bố.
- Unknown class được giữ; không được tăng coverage bằng cách ép low-confidence prediction.
- Test set vẫn sealed.

## 9. Phase L3 — Mở rộng human ground truth

**Cần human time và annotator thứ hai.**  
Thời gian: `5–10 ngày`, có thể chia batch.

### Việc làm

1. Mở rộng theo active learning: ưu tiên `unknown`, model disagreement, rare class và failure taxonomy; không chọn random thuần túy.
2. Giữ road-segment/scene-cluster split.
3. Mục tiêu release ban đầu: `700/150/150` nếu human budget cho phép.
4. Chỉ báo subgroup metric khi mỗi class/subgroup có `>=30` approved validation/test instances.

### Gate trước khi train semantic head

- Mỗi primary class có `>=100` approved train examples.
- Mỗi primary class có `>=30` approved val/test examples.
- Agreement gate L1 vẫn pass sau khi mở rộng.
- Release validator pass, hashes và reviewer identity/time đầy đủ.

## 10. Phase L4 — Lightweight semantic head

**Chỉ bắt đầu sau L3 gate; nếu data không đủ, giữ H0-T.**  
Thời gian: `3–5 ngày`.

### Experiment matrix

| Run | Geometry | Semantic method | Temporal | Vai trò |
|---|---|---|---|---|
| S0 | frozen | occupancy heuristic | no | baseline |
| S1 | frozen | engineered features | yes | low-cost baseline |
| S2 | frozen | lightweight strip CNN | no | learned appearance |
| S3 | frozen | lightweight strip CNN | yes | candidate deployment |

### Quy tắc

- Frozen geometry không update gradient.
- Cùng split, augmentation, seed `17/29/43` cho learned candidates.
- Primary selection dùng validation macro-F1, false legal-warning rate, unknown coverage, p95 latency và stability.
- Không tạo composite score tùy ý.

### Gate

- S3 phải thắng H0-T trên validation và không tăng false legal-warning rate.
- Full sealed test chạy một lần sau freeze.
- ONNX export/parity và A73 runtime pass trước khi tích hợp.

## 11. Phase C0 — Calibration protocol freeze

**Có thể làm ngay, không cần A73.**  
Thời gian: `0.5–1 ngày`.

### Việc làm

1. Tạo protocol cho camera id, resolution, rotation, crop, autofocus/exposure/EIS metadata, board size, square size và mount identity.
2. Thêm capture-diversity checks: center/corners, near/far, roll/pitch views.
3. Thêm train/holdout calibration split và per-view outlier report.
4. Giữ default hard fail `>1.0 px`; đặt project quality target `<=0.5 px`, nhưng không gọi đó là metric centimet accuracy.

### File dự kiến

- Tạo `configs/lane/a73_calibration_protocol.json`.
- Tạo `src/adas_baselines/lane/calibration_quality.py`.
- Mở rộng `scripts/calibrate_a73_camera.py`.
- Mở rộng `tests/lane/test_calibrate_a73_camera.py`.

### Gate

- Synthetic calibration tests pass.
- Outlier/insufficient-coverage input fail closed.
- Profile hash thay đổi khi bất kỳ canonical field thay đổi.

## 12. Phase C1 — A73 intrinsic calibration

**Cần A73 + checkerboard đã đo + USB/ADB đã authorize.**  
Thời gian: `0.5–1 ngày` sau khi thiết bị sẵn sàng.

### Capture protocol

- Hard minimum hiện tại: `8` valid views.
- Project target: `20–30` valid views đa dạng vị trí/góc/khoảng cách.
- Không resize calibration images.
- Toàn bộ ảnh phải cùng camera id, resolution, rotation và capture mode.
- Lưu source image hashes và failed-detection reasons.

### Command khung

```powershell
$PROJECT_ROOT = (Get-Location).Path
$ARTIFACT_ROOT = if ($env:ADAS_QUAN_ARTIFACT_ROOT) {
  $env:ADAS_QUAN_ARTIFACT_ROOT
} else {
  Join-Path $PROJECT_ROOT "artifacts\quan"
}
$CAL_ROOT = Join-Path $ARTIFACT_ROOT "calibration\a73"
$CONTRACT_ROOT = Join-Path $CAL_ROOT "camera_contract"
$CHECKERBOARD_ROOT = Join-Path $CAL_ROOT "checkerboard"

pwsh scripts/probe_a73_camera_contract.ps1 `
  -OutputRoot $CONTRACT_ROOT

$contractReportPath = Join-Path $CONTRACT_ROOT "camera_contract_report.json"
$contractReport = Get-Content -LiteralPath $contractReportPath -Raw | ConvertFrom-Json
if ($contractReport.status -ne "pass") {
  throw "Camera contract probe failed: $contractReportPath"
}
$camera = $contractReport.camera_contract

$requiredMeasurements = @(
  "A73_CHECKERBOARD_INNER_COLUMNS",
  "A73_CHECKERBOARD_INNER_ROWS",
  "A73_CHECKERBOARD_SQUARE_SIZE_M",
  "A73_CAMERA_HEIGHT_M",
  "A73_CAMERA_PITCH_DEG",
  "A73_CAMERA_ROLL_DEG",
  "A73_CAMERA_YAW_DEG",
  "A73_CAMERA_OFFSET_M"
)
foreach ($name in $requiredMeasurements) {
  if ([string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))) {
    throw "Measure the physical value and set `$env:$name before calibration."
  }
}

python scripts/calibrate_a73_camera.py `
  --images $CHECKERBOARD_ROOT `
  --columns ([int]$env:A73_CHECKERBOARD_INNER_COLUMNS) `
  --rows ([int]$env:A73_CHECKERBOARD_INNER_ROWS) `
  --square-size-m ([double]$env:A73_CHECKERBOARD_SQUARE_SIZE_M) `
  --minimum-views 20 `
  --max-reprojection-error-px 1.0 `
  --protocol (Join-Path $PROJECT_ROOT "configs\lane\a73_calibration_protocol.json") `
  --camera-id $camera.camera_id `
  --camera-height-m ([double]$env:A73_CAMERA_HEIGHT_M) `
  --camera-pitch-deg ([double]$env:A73_CAMERA_PITCH_DEG) `
  --camera-roll-deg ([double]$env:A73_CAMERA_ROLL_DEG) `
  --camera-yaw-deg ([double]$env:A73_CAMERA_YAW_DEG) `
  --camera-offset-m ([double]$env:A73_CAMERA_OFFSET_M) `
  --rotation-degrees ([int]$camera.analysis_rotation_degrees) `
  --stabilization-mode $camera.stabilization_mode `
  --crop-left ([int]$camera.crop_left) `
  --crop-top ([int]$camera.crop_top) `
  --crop-right ([int]$camera.crop_right) `
  --crop-bottom ([int]$camera.crop_bottom) `
  --profile-output (Join-Path $CAL_ROOT "profile.json") `
  --report-output (Join-Path $CAL_ROOT "calibration_report.json")
```

Tám biến `A73_*` là physical measurements; agent phải dừng nếu chưa đo, không tự điền. Camera ID, rotation, stabilization và crop phải đọc từ camera-contract probe, không gõ tay.

### Gate

- >=20 valid views theo target; nếu chỉ 8–19, status `minimum_pass_quality_pending`.
- Mean reprojection <=1.0 px hard gate; quality target <=0.5 px.
- Per-view P95 và held-out error được báo, không chỉ mean.
- Profile import và checksum tamper test pass trên Android.

## 13. Phase C2 — Extrinsic/ground-plane và repeated mount

**Cần rigid mount, thước/laser, level và khu vực phẳng an toàn.**  
Thời gian: `1–2 ngày`.

### Việc làm

1. Đo camera height, lateral offset, pitch/yaw/roll hoặc solve từ known ground points.
2. Tạo ground-control grid có measured points từ gần đến xa.
3. Calibrate, tháo/lắp mount và lặp lại `3` lần.
4. Báo extrinsic variance và metric reprojection error theo distance bin.
5. Nếu repeated-mount variance lớn, profile phải gắn với mount/session và invalid khi remount.

### File dự kiến

- Tạo `scripts/validate_a73_ground_control.py`.
- Tạo `tests/lane/test_validate_a73_ground_control.py`.
- Artifact: `$env:ADAS_QUAN_ARTIFACT_ROOT\calibration\a73\ground_control\`; nếu biến chưa được đặt, dùng `artifacts\quan\calibration\a73\ground_control\` trong repo.

### Metrics/gate

- Lateral MAE/RMSE/P95 theo distance bin.
- Crossing precision/recall/F1 tại `0 cm`.
- Warning accuracy tại `5 cm` và `10 cm`.
- Numeric cm output chỉ cho operating domain có P95 absolute error `<=10 cm`; ngoài domain phải suppress số.

## 14. Phase C3 — Physical intrusion benchmark

**Cần đường/khu thử an toàn và measured offsets.**  
Thời gian: `1–2 ngày`.

### Protocol

- Offsets: `-50, -30, -20, -10, -5, 0, 5, 10, 20, 30, 50 cm`.
- Trái/phải, straight/curve nếu có, low/high distance bins.
- Tối thiểu ba repeat cho mỗi critical offset `-10, -5, 0, 5, 10`.
- Báo coverage/abstention cùng accuracy; không loại bỏ frame fail.

### Gate

- Raw measurements, timestamp, profile hash, mount id và source frame hashes đầy đủ.
- Error bars/CI hoặc bootstrap interval được báo.
- Không gọi A73 dashcam footage là metric GT nếu không có measured offset.

## 15. Phase C4 — Drift, road slope và runtime robustness

**Cần A73 và các run thật; có thể để sau C3.**  
Thời gian: `2–3 ngày`.

### Việc làm

- Test day/night, glare, rung, thermal, slight pitch/roll và road slope.
- Dùng IMU/horizon/vanishing-point cues là drift detector, không tự online-recalibrate trong phase đầu.
- Khi drift vượt threshold: `CALIBRATION_INVALID`, metric output `null`.
- Chạy 60-second smoke trước, sau đó 1,800-second stability.

### Gate

- Không có stale numeric output khi profile/session invalid.
- Recovery sau interruption được đo.
- Throughput và thermal evidence gắn cùng profile/model hashes.

## 16. Lịch thực thi và phụ thuộc

| Thứ tự | Phase | Có thể làm ngay? | Blocker |
|---:|---|---|---|
| 1 | L0 + C0 | Có | Không |
| 2 | L1 | Có một phần | Annotator thứ hai để release-grade agreement |
| 3 | L2 | Sau pilot | Pilot approved labels |
| 4 | C1 | Chưa | A73 + checkerboard |
| 5 | C2 | Chưa | Rigid mount + measurement tools + safe flat area |
| 6 | L3 | Có khi có human budget | Hai annotator/adjudication |
| 7 | L4 | Chưa | Đủ class-balanced approved labels |
| 8 | C3 | Chưa | Ground-control setup |
| 9 | C4 | Chưa | Physical runtime access |

L0/C0 có thể chạy song song. L1/L2 không phụ thuộc Triết/Khang. C1–C4 không phụ thuộc detector/range nhưng phụ thuộc A73 và physical resources.

## 17. Ước tính mức tăng điểm có điều kiện

| Mốc | Legal semantics | Calibration | Điều kiện |
|---|---:|---:|---|
| Hiện tại | 5.0 | 3.5 | Tooling + software evidence |
| Sau L0/L1 và C0 | 6.0–6.5 | 4.0–4.5 | Pilot/protocol có provenance; chưa claim accuracy |
| Sau L2 và C1 | 6.5–7.0 | 5.5–6.0 | Temporal baseline + physical intrinsic profile |
| Sau L3/L4 và C2/C3 | 8.0–8.5 | 7.5–8.5 | Human GT + model/heuristic benchmark + metric ground control |
| Sau C4/A73 release evidence | 8.5+ | 8.5+ | Drift/fail-closed/thermal/recovery pass |

Đây là estimate theo rubric, không phải điểm được đảm bảo. Chỉ evidence pass mới làm thay đổi điểm.

## 18. Verification matrix

| Requirement | Test/evidence |
|---|---|
| Không leakage | scene-group split report + duplicate audit |
| Human label tin cậy | agreement report + adjudication queue |
| Style classifier | raw predictions + confusion matrix + calibration + unknown coverage |
| Legal warning | rule-engine tests + false-warning analysis |
| Intrinsic calibration | per-view/held-out reprojection report |
| Extrinsic/metric accuracy | ground-control raw measurements + error-by-distance |
| Mount robustness | three independent mount sessions |
| Runtime safety | smoke/stability/recovery/thermal telemetry |
| Reproducibility | source/config/data/profile/model SHA-256 + exact commands |

## 19. Nguồn nghiên cứu

Metadata/URL được kiểm tra ngày 2026-09-28:

1. Automatic Detection and Classification of Road Lane Markings Using Onboard Vehicular Cameras: https://doi.org/10.1109/TITS.2015.2438714
2. VIL-100 video instance lane detection: https://doi.org/10.1109/ICCV48922.2021.01539
3. Video Instance Lane Detection via Deep Temporal and Geometry Consistency: https://doi.org/10.1145/3503161.3547914
4. BDD100K: https://arxiv.org/abs/1805.04687
5. CLRerNet/LaneIoU: https://doi.org/10.1109/WACV57701.2024.00121
6. Camera calibration for lane and obstacle detection: https://doi.org/10.1109/ITSC.1999.821081
7. OpenCV calibration tutorial reference: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
8. OpenCV ChArUco reference: https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html
9. QCVN 41:2024/BGTVT: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/51-bgtvt-kem.pdf

OpenCV documentation returned HTTP 403 to the automated fetch in this session; the URLs are retained as official references, but no current API-shape claim is based solely on that failed fetch.

### 19.1 Nguồn nào được dùng cho phase nào

| Phase/quyết định | Nguồn evidence | Cách sử dụng và giới hạn |
|---|---|---|
| L0/L1 ontology và legal review | QCVN 41:2024/BGTVT | Khóa vocabulary vạch, ego-side và crossing rule. QCVN không thay thế annotation ground truth trên ảnh. |
| L1 agreement protocol | Lane-marking classification, IEEE T-ITS 2015 | Cơ sở tách appearance/style classification khỏi lane geometry; metric cuối vẫn phải tính trên human-approved Vietnam-domain data. |
| L2 temporal aggregation | VIL-100; Video Instance Lane Detection via Deep Temporal and Geometry Consistency | Cơ sở đánh giá frame-only so với temporal consistency. Không sao chép training recipe hoặc coi video benchmark nước ngoài là Vietnam legal GT. |
| L3 sampling/pretraining | BDD100K | Dùng taxonomy/data diversity để tham khảo pretraining và active-learning strata; không thay ego-side/QCVN labels. |
| L4 geometry compatibility | CLRerNet/LaneIoU | Giữ geometry frozen và đánh giá semantic sidecar mà không làm sai lane geometry contract. |
| C0/C1 intrinsic calibration | OpenCV calibration tutorial; OpenCV ChArUco reference | Checkerboard là luồng hiện hành; ChArUco chỉ được thêm khi partial-view/detection coverage trở thành blocker. API thực thi phải đối chiếu với OpenCV đã cài trong environment. |
| C2/C3 metric validation | Camera calibration for lane and obstacle detection, IEEE ITSC 1999 | Phân biệt image reprojection quality với metric road-plane accuracy; claim centimet bắt buộc có measured ground-control offsets. |

Mọi metric nội bộ, ngưỡng gate và estimate điểm trong tài liệu này là project protocol, không được gán nhầm thành kết luận của paper/QCVN.

## 20. Definition of Done

### Legal semantics

- Human-approved val/test có class support đủ.
- Agreement/adjudication pass.
- H0/H0-T/H1 comparison có raw evidence.
- `unknown` và false legal-warning rate được báo.
- Test chỉ chạy sau freeze.
- ONNX/A73 runtime pass nếu dùng learned head.

### Physical calibration

- Intrinsic profile đo thật, checksum pin, camera contract match.
- Per-view + held-out error pass.
- Extrinsic/ground-control benchmark và repeated-mount evidence pass.
- Operating domain và uncertainty envelope được khai báo.
- Numeric centimet output fail closed ngoài validated domain.
- 30-minute A73 stability/recovery/thermal evidence pass.

Không tuyên bố hoàn thành chỉ vì có calibration JSON, reprojection error thấp, machine labels, unit tests hoặc một video demo đẹp.

## 21. Trạng thái thực thi ngày 2026-09-28

Machine-readable handoff: `artifacts/quan/lane_legal/phase_l0_c0_l1_l2_status.json`.

| Phase | Trạng thái | Evidence | Gate còn lại |
|---|---|---|---|
| L0 | `complete` | `artifacts/quan/lane_legal/pilot_v1/selection_report.json`; pilot `100` frame, `80/20/0`, `45` scene cluster, sealed test không bị mở | Không |
| C0 | `software_complete` | `configs/lane/a73_calibration_protocol.json`; capture-diversity, deterministic holdout, per-view/P95/outlier và hard-gate tests | Cần ảnh checkerboard đo thật để chạy C1, không phải blocker của C0 |
| L1 | `provisional_agent_review_complete` | Hai agent độc lập đã ghi `annotator_a.jsonl` và `annotator_b.jsonl`; overlap `36` frame/`48` group, geometry disagreement `0.0`, semantic kappa `0.333–0.444` | Agent review có `human_verified=false`; agreement chưa đạt `0.80`, cần named-human adjudication và không được claim legal accuracy |
| L2 | `software_complete_data_blocked` | `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json`; evaluator fail-closed với `evaluated_markings=0` | Cần human-approved validation markings từ L1 để benchmark H0/H0-T |

Provenance chính:

- Pilot manifest SHA-256: `f070d02c4d0c411dace74c8936e54b41133452ff92729fa9c044db825a0e7077`.
- Candidate manifest SHA-256: `447de9383f90564f85b9cffe02d0a08b2c4a8ca696b2f39492d8be0522d6bb41`.
- Strict-audited manifest SHA-256: `4875088432ae9d83f3d6fa6737f1d8ea59d53ccb88b4f87d46628394403bb70d`.
- L2 incomplete report SHA-256: `3084cfb882008de63a57a9b1a2aafcaf15ea823388c2685509711511d59d518f`.
- Independent-agent review status: `artifacts/quan/lane_legal/pilot_v1/independent_agent_annotation_status.json`.

`L1` release-grade và benchmark dữ liệu `L2` chưa hoàn thành. Hai agent labels chỉ được dùng làm diagnostic pre-review/adjudication queue; không được thay named-human ground truth hoặc chuyển `provisional` thành `complete`.
