# Output contract v2: geometric range và metric lane position

`adas_baselines.contracts_v2` mở rộng contract v1 mà không thay đổi schema v1.
Các artifact cũ tiếp tục được đọc bằng `adas_baselines.contracts`; code mới nâng
cấp record trong bộ nhớ qua `FrameRecordV2.from_v1()`.

## Quy ước chung

- `contract_version` của frame v2 là `2.0`.
- Timestamp dùng monotonic nanoseconds (`timestamp_ns`).
- Hệ tọa độ vehicle: `x` hướng tới trước, `y` hướng trái, `z` hướng lên.
- Khoảng cách dọc được đo từ mốc front bumper đã cấu hình tới target contact
  point/footprint gần nhất.
- Giá trị không hợp lệ hoặc chưa biết dùng JSON `null`; không dùng `-1`, `NaN`
  hoặc `inf`.
- Reader reject field lạ, kiểu sai và version không hỗ trợ.
- `reason_codes` giải thích mọi trường hợp abstention/degradation.

## `RangeAuxEstimate`

Output của auxiliary head cho từng track:

| Field | Kiểu | Ý nghĩa |
|---|---|---|
| `track_id` | string | ID ổn định của tracker |
| `broad_class` | enum | `person/bicycle/motorcycle/car/bus/truck` |
| `size_family` | string/null | Nhóm kích thước dự đoán |
| `size_family_confidence` | float/null | Xác suất nhóm kích thước |
| `dimensions_m` | `[L,W,H]`/null | Kích thước metric sau prior + residual |
| `dimensions_sigma_m` | `[σL,σW,σH]`/null | Uncertainty kích thước |
| `yaw_deg` | float/null | Allocentric yaw |
| `yaw_sigma_deg` | float/null | Uncertainty yaw |
| `contact_point_px` | `[u,v]`/null | Ground-contact keypoint trong ảnh gốc |
| `contact_point_sigma_px` | float/null | Uncertainty keypoint |
| `timestamp_ns` | int | Timestamp của camera frame |

## `GeometricRangeEstimate`

| Field | Kiểu | Ý nghĩa |
|---|---|---|
| `track_id` | string | Target track |
| `range_longitudinal_m` | float/null | Range dọc đã fuse |
| `range_lateral_m` | float/null | Offset ngang, dương về bên trái |
| `range_sigma_m` | float/null | Standard deviation của range |
| `size_range_m` | float/null | Cue từ dimension/yaw |
| `ground_plane_range_m` | float/null | Cue từ contact point/IPM |
| `temporal_range_m` | float/null | Cue từ temporal filter |
| `valid_cues` | string[] | Cue còn fresh và hợp lệ |
| `confidence` | `[0,1]` | Confidence tổng hợp |
| `stale` | boolean | Không còn measurement mới trong TTL |
| `reason_codes` | string[] | Lý do degradation/abstention |
| `timestamp_ns` | int | Thời điểm estimate |

Fusion hiện hành dùng inverse-variance weighting. Nếu hai cue lệch quá ngưỡng
`3σ`, output abstain (`range_longitudinal_m=null`) với
`CUE_DISAGREEMENT_3SIGMA`. Cue quá 300 ms bị loại mặc định; khi không còn cue
hợp lệ, output có `NO_VALID_RANGE_CUE` và không giữ giá trị cũ vô hạn.

## `LanePositionEstimate`

| Field | Kiểu | Ý nghĩa |
|---|---|---|
| `lane_width_m` | float/null | Khoảng cách giữa hai boundary tại front axle |
| `center_offset_m` | float/null | Ego center trừ lane center; dương là lệch trái |
| `left_clearance_m` | float/null | Khoảng hở từ footprint tới boundary trái |
| `right_clearance_m` | float/null | Khoảng hở từ footprint tới boundary phải |
| `left_intrusion_m` | float/null | Mức vượt boundary trái, luôn không âm |
| `right_intrusion_m` | float/null | Mức vượt boundary phải, luôn không âm |
| `correction_to_center_m` | float/null | Dương: dịch trái; âm: dịch phải |
| `heading_error_deg` | float/null | Sai lệch heading ego so với lane center |
| `lateral_velocity_mps` | float/null | Dương sang trái |
| `time_to_lane_crossing_s` | float/null | TLC theo hướng chuyển động ngang |
| `uncertainty_m` | float/null | Uncertainty metric tổng hợp |
| `state` | enum | State machine output |
| `reason_codes` | string[] | Lý do thiếu/degraded output |
| `timestamp_ns` | int | Thời điểm estimate |

Các state hợp lệ: `UNKNOWN`, `CENTERED`, `APPROACHING_LEFT/RIGHT`,
`INTRUDING_LEFT/RIGHT`, `SEVERE`, `RECOVERING`.

Nếu chỉ thấy một boundary, module vẫn xuất clearance/intrusion cho phía đó nhưng
để `lane_width_m`, `center_offset_m` và `correction_to_center_m` là `null`.
Calibration hoặc road plane không hợp lệ bắt buộc trả `UNKNOWN`.

## `TrackLaneRelation`

Quan hệ của từng track với ego-lane sau khi ghép track từ Triết và geometric
range từ Khang:

| Field | Kiểu | Ý nghĩa |
|---|---|---|
| `track_id` | string | ID ổn định của tracker |
| `relation` | enum | `SAME_LANE`, `ADJACENT`, `CUT_IN`, `OUTSIDE_COVERAGE`, `UNKNOWN` |
| `lane_interval_m` | `[right_y,left_y]`/null | Ego-lane tại longitudinal range của track |
| `current_lateral_interval_m` | `[min_y,max_y]`/null | Footprint ngang hiện tại |
| `predicted_lateral_interval_m` | `[min_y,max_y]`/null | Footprint ngang sau prediction horizon |
| `prediction_horizon_s` | float | Horizon dùng để phát hiện cut-in |
| `freshness_ms` | float/null | Tuổi lớn nhất của lane/track/range input |
| `uncertainty_m` | float/null | Uncertainty metric của track/range |
| `reason_codes` | string[] | Bằng chứng hoặc lý do abstain |
| `timestamp_ns` | int | Timestamp monotonic của quyết định |

Relation chỉ được tính khi calibration hợp lệ, hai boundary đủ để tạo corridor
và lane/track/range còn fresh. One-boundary hoặc stale input phải trả `UNKNOWN`;
track ngoài longitudinal/lateral coverage trả `OUTSIDE_COVERAGE`.

Geometry core nội suy piecewise-linear theo lane polyline và kiểm tra boundary
tại từng góc ego footprint. Curve/spline fitting có regularization và temporal
lane tracking vẫn là phần tích hợp tiếp theo trước khi benchmark đường thật.

## `LaneAlert`

`LaneAlert` tách severity hình học (`position_severity`) khỏi luật loại vạch
(`legal_severity`). Numeric correction chỉ xuất khi `uncertainty_m <= 0.10 m`
và được làm tròn theo bước 5 cm. Audio/haptic mặc định cần cả cảnh báo urgent và
speed đáng tin cậy từ 15 km/h trở lên.

## API triển khai

- `adas_baselines.depth.geometric.estimate_size_range`
- `adas_baselines.depth.geometric.estimate_ground_contact_range`
- `adas_baselines.depth.geometric.fuse_range_cues`
- `adas_baselines.depth.geometric.GeometricRangeFilter`
- `adas_baselines.lane.position.estimate_lane_position`
- `adas_baselines.lane.position.LaneWarningStateMachine`
- `adas_baselines.lane.position.build_lane_alert`
- `adas_baselines.lane.relation.classify_track_lane_relation`

## Phạm vi hiện tại

Contract và geometry core không tự thực hiện các phần sau:

- train detector hoặc auxiliary head;
- ước lượng IMU attitude và đồng bộ camera–IMU;
- undistort ảnh hoặc calibration wizard;
- Android camera/runtime scheduling;
- legal-line classifier;
- dense-depth baseline offline.

Các thành phần trên cung cấp input cho contract/core hoặc được tích hợp ở các
phase tiếp theo; core hiện tại không giả lập dữ liệu chưa có.
