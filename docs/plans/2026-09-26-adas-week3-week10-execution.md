# ADAS Week 3-10 execution freeze

Ngày khóa: 2026-09-26  
Deadline: 2026-11-15  
Target: một applied/ITS integrated paper-ready draft và một research APK MVP
chất lượng cao chạy offline trên Samsung A73. Mục tiêu nội bộ là 8.5/10 cho cả
paper và research MVP; đây là acceptance target, không phải kết quả đã đo.

## 1. Phạm vi đã khóa

- Một paper tích hợp; không tách thành ba paper độc lập trong giai đoạn này.
- Object screening chỉ gồm YOLOv10n/s/m và ByteTrack.
- Lane giữ shortlist CLRNet-R18/LaneATT-R18; UFLD-R18 là deployment fallback.
- Dense depth chỉ là offline baseline; không đóng gói vào APK.
- APK chỉ đóng gói một detector và một lane model sau model freeze tuần 5.
- Calibration MVP dùng profile tạo offline và import vào app.
- Legal-line semantics là secondary output và không được chặn release.
- Core release ưu tiên detector/tracking, lane, geometric range/TTC, metric lane
  position, calibration, uncertainty/abstention và warning.
- Range auxiliary Android deployment, NNAPI, automatic in-app calibration,
  legal semantics và dense-depth runtime là stretch goals.
- Không tạo model output giả khi checkpoint, calibration hoặc runtime contract
  chưa hợp lệ.
- KITTI/public ground truth chịu trách nhiệm range accuracy; CARLA chịu trách
  nhiệm metric lane accuracy; A73 chịu trách nhiệm latency, thermal,
  reliability và qualitative perception evidence.
- Không claim real-world centimet accuracy từ A73 video hiện có vì không có
  measured ground truth.

Runtime lock được lưu tại
`configs/integration/android_a73_mvp.json`. Contract mới được mô tả tại
`docs/output-contract-v2.md`; contract v1 vẫn giữ nguyên cho artifact cũ.

## 2. Trạng thái có bằng chứng tại cuối tuần 3

| Hạng mục | Trạng thái | Evidence |
|---|---|---|
| Python contract v2 | Implemented và unit-tested | `src/adas_baselines/contracts_v2.py`, `tests/test_contracts_v2.py` |
| Geometry-first range core | Implemented và unit-tested | `src/adas_baselines/depth/geometric.py`, `tests/depth/test_geometric.py` |
| Metric lane position/warning core | Implemented và unit-tested | `src/adas_baselines/lane/position.py`, `tests/lane/test_position.py` |
| LaneATT worker control | Reproducible patch + launcher config | `patches/laneatt-configurable-workers.patch`, `scripts/train_official_lane.sh` |
| Android contract/core parity | Kotlin models, fusion, state machine và golden JSON | `android/app/src/main/java/com/fa26ai71/adas/`, `android/app/src/test/` |
| Android camera shell | CameraX preview, latest-frame analysis và fail-closed UI | `android/app/src/main/java/com/fa26ai71/adas/MainActivity.kt` |
| Android calibration import | Strict JSON import, camera/resolution/mount validation | `android/app/src/main/java/com/fa26ai71/adas/calibration/` |
| Android IMU probe | Sensor capability selection, timestamp logger, mount drift tracker | `android/app/src/main/java/com/fa26ai71/adas/sensors/` |
| ONNX runtime boundary | Real ORT session interface; missing assets return unavailable | `android/app/src/main/java/com/fa26ai71/adas/inference/` |
| Evidence provenance v1 | Strict KITTI/CARLA/A73 metadata, artifact identity binding và nested model hash validation | `src/adas_baselines/manifests.py`, `tests/test_manifests_cli.py` |
| Android quality gates | Four UI states, thermal monitoring, model SHA pinning và fresh-output gate | `android/app/src/main/java/com/fa26ai71/adas/runtime/`, `android/app/src/main/java/com/fa26ai71/adas/inference/` |
| APK build | Debug build generated locally | `android/app/build/outputs/apk/debug/app-debug.apk` |
| A73 install/live validation | Pending device connection | Không có ADB device trong lần kiểm tra tuần 3 |
| Training/confirmation results | Pending real jobs | Không suy diễn từ smoke test hoặc checkpoint chưa freeze |
| Frozen Android model manifest | Pending W5 selection/export | App remains fail-closed while model hashes are unpinned |
| Successful live inference gate | Pending W6 integration | `READY` cannot appear before a fresh valid pipeline output |

The APK shell deliberately displays `--` and disables metric warnings until the
camera, imported calibration and both deployment sessions pass the runtime
gate. Runtime UI có bốn state: `READY`, `DEGRADED`, `CALIBRATION_INVALID` và
`THERMAL_LIMITED`. `READY` chỉ được phép sau khi model hash đã pin, ONNX sessions
mở thành công và pipeline đã tạo ít nhất một output hợp lệ còn fresh.

## 3. Ownership và handoff contract

| Thành viên | Primary ownership | Handoff bắt buộc |
|---|---|---|
| Quân | Lane, contract v2, Android UI/integration | Lane ONNX, preprocessing/decoding spec, parity fixtures, lane metrics |
| Triết | YOLOv10, ByteTrack, detector export/runtime | Detector ONNX, class map, NMS/thresholds, parity fixtures, tracking config |
| Khang | Range auxiliary, geometry/IMU/TTC | Aux ONNX hoặc fallback config, priors, calibration schema, TTC fixtures |
| Cả nhóm | Device data, benchmark, paper, demo | Signed freeze checklist và cross-review |

Không truyền checkpoint như interface. Mỗi module phải truyền prediction qua
contract v2 với cùng timestamp, units, coordinate convention và null semantics.

## 4. Research questions đã khóa

1. Geometry fusion có giảm vehicle range MAE trong 0-30 m so với fixed broad-
   class size hay không?
2. Dimension/yaw/contact-point auxiliary head đóng góp bao nhiêu so với size
   distribution prior?
3. IMU pitch/roll compensation cải thiện range và lane-position error bao nhiêu?
4. Metric lane intrusion trên CARLA có đạt MAE hữu dụng và crossing F1 đã đặt
   ra hay không?
5. Ego-lane gating giảm false collision warnings bao nhiêu so với detector/range
   không dùng lane context?
6. Pipeline có duy trì tối thiểu 12 risk updates/s, capture-to-warning p95 không
   quá 200 ms và giữ ít nhất 80% throughput sau thermal soak hay không?

Mọi câu trả lời phải tách `paper-reported`, `desktop-reproduced` và
`Android-deployed`. Final test chỉ được chạy sau model/config freeze.

## 5. Experiment matrix tối thiểu

### Object/tracking

| ID | Detector | Seeds | Tracker | Mục đích |
|---|---|---:|---|---|
| O0 | YOLOv10n | 17/29/43 | None | Detector Pareto candidate |
| O1 | YOLOv10s | 17/29/43 | None | Detector Pareto candidate |
| O2 | YOLOv10m | 17 | None | Screening accuracy reference |
| O3 | Frozen deployment detector | Frozen | ByteTrack | End-to-end tracking/TTC input |

Giữ cùng BDD100K split, resolution, evaluator và augmentation contract. Chỉ gắn
ByteTrack sau khi detector ranking đã freeze.

### Lane

| ID | Model | Seeds | Vai trò |
|---|---|---:|---|
| L0 | CLRNet-R18 | 17/29/43 | Accuracy shortlist |
| L1 | LaneATT-R18 | 17/29/43 | Balanced shortlist |
| L2 | UFLD-R18 | Frozen existing run | Android fallback |

Deployment parity gate: ONNX validation F1 không giảm quá 0.5 percentage point
so với PyTorch dưới cùng evaluator.

### Range/TTC ablation

| ID | Size | Auxiliary | Ground plane | IMU | Temporal |
|---|---:|---:|---:|---:|---:|
| D0 | Fixed broad class | No | No | No | No |
| D1 | Distribution | No | No | No | No |
| D2 | Distribution | Dimension/yaw | No | No | No |
| D3 | No | Contact point | Yes | No | No |
| D4 | Distribution | Full | Yes | No | No |
| D5 | Distribution | Full | Yes | Yes | No |
| D6 | Distribution | Full | Yes | Yes | Yes |
| D7 | Offline dense-depth readout | No | No | No | Optional | 

Primary paper range evaluation là vehicle 0-30 m. Pedestrian, bicycle và
motorcycle được báo riêng với high-uncertainty policy.

### Lane-position ablation

| ID | Metric projection | Footprint | IMU | Temporal/TLC | Legal semantics |
|---|---:|---:|---:|---:|---:|
| P0 | No | No | No | No | No |
| P1 | IPM | No | No | No | No |
| P2 | IPM | Yes | No | No | No |
| P3 | IPM | Yes | Yes | No | No |
| P4 | IPM | Yes | Yes | Yes | No |
| P5 | IPM | Yes | Yes | Yes | Yes |

### End-to-end integration

- Component-swap evaluation: thay lần lượt detector, lane và range bằng oracle
  để đo error propagation.
- Recorded-video replay trước live camera.
- A73 thermal: tối thiểu 3 runs x 30 phút sau feature freeze.
- A73 soak: một run liên tục 120 phút, không crash và không queue frame cũ.
- A73 video: qualitative demo/failure analysis; không dùng để báo perception
  accuracy định lượng.
- Oracle/component-swap gồm GT box so với predicted box, GT lane so với
  predicted lane, và từng geometry cue so với fusion.

## 6. Paper outline freeze

1. Abstract.
2. Introduction và research gap.
3. Related work: mobile object detection/tracking, object-level range,
   monocular geometry, lane detection và lane departure metrics.
4. System overview và contract v2.
5. Object detector/tracker enabling pipeline.
6. Proposed geometry-first range, uncertainty fusion và TTC.
7. Proposed metric lane intrusion, centering correction và warning policy.
8. Dataset, calibration và experimental protocol.
9. Standalone results.
10. Ablation results.
11. End-to-end Android latency-throughput-thermal-reliability results.
12. Failure cases, negative results, safety limits và abstention.
13. Reproducibility statement.
14. Conclusion.

Object detector không được mô tả là novelty chính. Paper không dùng claim SOTA
nếu protocol không trùng hoàn toàn với paper/repository gốc.

## 7. Artifact convention

Mỗi run dùng cấu trúc:

```text
artifacts/<component>/<model>/<run_id>/
  config/
  environment/
  manifests/
  checkpoints/
  predictions/
  metrics/
  timing/
  failures/
  run_request.json
  manifest.json
  summary.json
```

`manifest.json` canonical phải nằm tại run root vì file hashes được resolve
relative với thư mục chứa manifest. Thư mục `manifests/` chỉ giữ index hoặc bản
copy, không phải manifest dùng để validate artifact.

Không thay runtime contract v2. Evidence provenance nằm tại
`manifest.metadata.evidence` với đúng sáu field:

```text
evidence_domain: kitti | carla | a73
ground_truth_type: dataset | simulator | none
claim_scope: quantitative | qualitative
model_hash: sha256
calibration_hash: sha256 | null
protocol_version: 1.0
```

Với A73 integrated run, `model_hash` là SHA-256 của một deterministic
`models_manifest.json` chứa hash detector, lane và optional auxiliary model.

`summary.json` tối thiểu phải có:

- source revision và dirty-state marker;
- model/checkpoint SHA-256;
- dataset/split manifest hash;
- seed, hardware và dependency snapshot;
- exact command;
- evaluator name/version/config;
- accuracy metrics, p50/p95 latency, peak VRAM/RAM;
- failure status và reason nếu run không hoàn thành.

Android evidence đặt tại:

```text
artifacts/android/a73/<run_id>/
  apk/
  device_profile.json
  calibration_profile.json
  runtime_log.jsonl
  thermal.csv
  latency.csv
  failure_cases/
  video/
  summary.json
```

## 8. Week gates và cut policy

| Tuần | Gate không được dời |
|---|---|
| W3 | Contract, research protocol và Android build shell khóa |
| W4 | KITTI/CARLA evidence protocol, device profile, first calibration, parity fixtures và export attempt |
| W5 | Detector/lane model freeze; auxiliary deploy/drop decision; contribution và paper claim freeze |
| W6 | Live Alpha hiển thị object, lane, range, TTC và correction; tối thiểu 8 risk updates/s |
| W7 | Feature freeze; 30-minute continuous run; fault injection; no frame queue |
| W8 | KITTI/CARLA evidence freeze; 3 x 30-minute thermal runs và 120-minute soak |
| W9 | Clean rerun, internal usability test, paper v1.0, RC APK và demo |
| W10 | Acceptance rerun và final archive |

Nếu trễ một tuần, cắt theo thứ tự: legal semantics, NNAPI, automatic in-app
calibration, auxiliary-head deployment, additional qualitative datasets. Không
cắt contract tests, calibration validation, abstention, device benchmark hoặc
paper limitations.

## 9. Acceptance gates cho mục tiêu 8.5

### Paper

- Range fusion giảm ít nhất 15% MAE so với fixed-size baseline trên KITTI
  vehicle 0-30 m; báo theo distance bin, class, orientation và occlusion.
- CARLA lane crossing F1 tại threshold 5 cm đạt ít nhất 0.90.
- Ba seeds cho trainable components, mean/std và bootstrap confidence interval.
- Có oracle/component-swap analysis, failure taxonomy và ít nhất một negative
  result được báo trung thực.
- Mọi bảng truy được về frozen config, run-root manifest và artifact hashes.
- Limitations ghi rõ: một A73, không real-world metric ground truth, không
  CAN/turn signal/radar và không phải certified ADAS.

Thiếu multi-seed, component-swap hoặc public/simulator quantitative evidence thì
không tự chấm paper 8.5.

### APK research MVP

- Tối thiểu 12 risk updates/s sau 30 phút; target 15 Hz.
- Capture-to-warning p95 không quá 200 ms.
- Không crash trong soak 120 phút; throughput giữ ít nhất 80% warmed-up rate.
- Invalid calibration, missing/corrupt model session hoặc critical thermal luôn
  tắt metric output; stale observation không tồn tại quá 300 ms.
- Model session phải khớp frozen SHA-256; file ONNX hợp lệ nhưng không được pin
  hash hoặc dùng sai artifact vẫn phải fail closed.
- Không hiển thị lane centimet khi uncertainty lớn hơn 10 cm.
- PyTorch-ONNX-Android parity đạt frozen gate.
- Ba thành viên hoàn thành scripted internal usability tasks.
- APK, models manifest, calibration, config và source revision đều có SHA-256.

Nếu chỉ đạt 10 Hz, chưa có soak test hoặc chưa có fault injection, app chỉ được
định vị ở khoảng 7.5-8.0/10.

## 10. Build và verification commands

Windows repository path hiện có Unicode và dấu phẩy, làm Kotlin/Gradle xử lý
path không ổn định. Dùng wrapper sau; script tự map repository sang drive ASCII:

```powershell
pwsh -NoProfile -File .\scripts\android_build.ps1
python -m pytest -q
```

POSIX:

```bash
bash scripts/android_build.sh
python -m pytest -q
```

Không gọi W3 complete cho phần device: camera preview mới chỉ được compile/build;
phải cài APK lên A73 và lưu runtime evidence ở tuần 4.
