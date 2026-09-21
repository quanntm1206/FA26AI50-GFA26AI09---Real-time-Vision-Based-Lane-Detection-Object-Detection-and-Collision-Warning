# Vietnam Lane Legal v2 và đo mức lấn làn

## Trạng thái trung thực

- Tooling schema, rule engine, CVAT converter, validators và CARLA protocol đã có.
- `candidate_set_v1` chỉ giữ làm provenance; không dùng để annotation hàng loạt.
- Pool v2 vẫn là `PENDING_HUMAN_REVIEW`; số frame đã có semantic annotation được duyệt hiện là `0`.
- Pool hiện hành: `E:\Đồ án\data\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening`.
- Pool hiện hành có 1.500 candidate, 90 scene clusters và automated cross-split leakage audit `PASS`; đây chưa thay thế human road-segment review.
- Human review package đã có `screening.csv` và 50 trang tại `screening_sheets/`.
- VNTS không có camera calibration hoặc ground-truth khoảng cách. Không dùng VNTS để báo accuracy theo centimet.
- CARLA là benchmark định lượng cho `signed_intrusion_m`; dashcam thật chỉ định tính nếu chưa có camera profile đo thực tế.

## Pipeline

```text
RGB frame
  -> physical lane stripes
  -> boundary grouping + ego-side marking
  -> legal semantics
  -> calibrated IPM / depth-fused ground projection
  -> ego-footprint distance
  -> temporal confirmation
  -> QCVN warning sidecar + visualization
```

Output contract `v1` không thay đổi. Legal semantics và lane intrusion được lưu trong sidecar riêng có version.

## Truth table bắt buộc

| Ego-side marking | Direction role | Crossing | Warning sau khi footprint vượt biên |
|---|---|---:|---|
| White solid | Same-direction separator | Không | `lane_departure` |
| White dashed | Same-direction separator | Có | `none` |
| Yellow solid | Opposite-direction divider | Không | `opposite_direction` |
| Double yellow, ego-side dashed | Opposite-direction divider | Có | `none` |
| Double yellow, ego-side solid | Opposite-direction divider | Không | `opposite_direction` |
| Thiếu color/style/direction/ego-side | Unknown | Chưa xác định | `unknown` |

Nhìn thấy vạch cấm không tự tạo warning. Warning chỉ phát khi temporal module xác nhận mép footprint xe chạm hoặc vượt legal boundary. Bảng trên phải được đối chiếu lần cuối với GVHD và văn bản QCVN chính thức trước khi viết kết luận pháp lý.

## Annotation model

Mỗi physical stripe là một `LaneMarking` riêng. Một `BoundaryGroup` liên kết một hoặc hai stripe. Vạch đôi phải có hai polyline riêng, cùng `boundary_group_id`; `ego_side_marking_id` chỉ stripe gần ego vehicle và là stripe rule engine dùng để quyết định quyền cắt.

```json
{
  "marking_id": "m-left-1",
  "boundary_group_id": "bg-left",
  "polyline_px": [[100, 700], [300, 400]],
  "color": "white",
  "style": "solid",
  "occluded": false,
  "truncated": false,
  "review_status": "approved",
  "visible_marking_polygon_px": null,
  "near_edge_polyline_px": null,
  "far_edge_polyline_px": null
}
```

## Human screening trước annotation

1. Tạo pool 1.500 candidate, chưa approve tự động.
2. Chạy visual leakage audit.
3. Mở `screening.csv`; human điền `human_decision`, `rejection_reason`, `reviewer_id`, `notes`.
4. Chỉ finalize khi có đúng `700 train / 150 val / 150 test` approved frame và không có scene overlap.
5. Sau đó mới tạo CVAT tasks.

```powershell
python scripts/screen_lane_legal_candidates.py export `
  --manifest "<POOL>/candidate_pool_manifest.jsonl" `
  --output "<POOL>/screening.csv"

python scripts/audit_lane_legal_candidate_leakage.py `
  --manifest "<POOL>/candidate_pool_manifest.jsonl" `
  --data-root "<POOL>" `
  --output "<POOL>/visual_leakage_report.json"

python scripts/screen_lane_legal_candidates.py finalize `
  --manifest "<POOL>/candidate_pool_manifest.jsonl" `
  --screening-csv "<POOL>/screening.csv" `
  --output "<POOL>/screened_manifest.jsonl" `
  --train 700 --val 150 --test 150
```

Lệnh finalize không tự chọn frame và sẽ fail nếu số lượng human-approved chưa đúng.

## CVAT attributes

Label `lane_marking` dùng polyline và các attributes:

- `marking_id`: unique trong frame.
- `color`: `white|yellow|other|unknown`.
- `style`: `solid|dashed|unknown`.
- `multiplicity`: `single|double|unknown`.
- `ego_relation`: `left_boundary|right_boundary|other`.
- `ego_side`: `true|false`.
- `direction_role`: `same_direction_separator|opposite_direction_divider|road_edge|unknown`.
- `occluded`, `truncated`: boolean.
- `review_status`: `pending|approved|rejected`.

Optional geometry labels, dùng cùng CVAT `group_id`: `lane_marking_polygon`, `lane_near_edge`, `lane_far_edge`. Nếu cạnh vạch không rõ thì để `null`; không ước lượng bằng mắt.

## Đo lấn làn

Đại lượng chính là `signed_intrusion_m`: âm khi mép xe còn trong làn, bằng 0 khi vừa chạm boundary, dương khi footprint đã vượt boundary.

Nguồn scale chính là calibrated ground-plane/IPM. Metric depth chỉ hiệu chỉnh mặt đường, phát hiện projection không đáng tin và ước lượng uncertainty. Nếu thiếu calibration hoặc road-plane confidence thấp, output phải là `null` kèm reason code; không hiển thị một số centimet giả.

## Benchmark

- Geometry: `MAE_cm`, `RMSE_cm`, `P95_absolute_error_cm`.
- Crossing: precision/recall/F1 tại `0 cm`.
- Warning: accuracy tại `5 cm` và `10 cm`, false-warning rate, delay.
- Báo riêng theo left/right, straight/curve, flat/slope, weather và lane case.
- CARLA offsets: `-50, -30, -20, -10, -5, 0, 5, 10, 20, 30, 50 cm`.
- Modes: `oracle` và `predicted`.

## QA bắt buộc

- Pilot 100 frame với hai annotator độc lập.
- Double-label 140/700 train và 100% validation/test.
- Người thứ ba adjudicate disagreement.
- Cohen's kappa mục tiêu `>= 0.80` cho semantic labels.
- Mean normalized polyline disagreement `<= 1%` đường chéo ảnh.
- Chỉ báo metric subgroup khi validation + test có ít nhất 30 approved instances.

## References

- QCVN 41:2024/BGTVT: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/51-bgtvt-kem.pdf
- 3D-LaneNet: https://arxiv.org/abs/1811.10203
- Metric3D: https://arxiv.org/abs/2307.10984
- BDD100K: https://arxiv.org/abs/1805.04687
- CULane/SCNN: https://arxiv.org/abs/1712.06080
- UFLD: https://arxiv.org/abs/2004.11757
- CLRNet: https://arxiv.org/abs/2203.10350
