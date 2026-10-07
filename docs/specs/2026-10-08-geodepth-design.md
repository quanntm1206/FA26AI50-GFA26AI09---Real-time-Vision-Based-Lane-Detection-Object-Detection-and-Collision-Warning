# GeoDepth — khoảng cách xe bằng tam giác đồng dạng + phân loại loại xe

Ngày: 2026-10-08 · Owner: Khang · Trạng thái: **DRAFT chờ review**

## 1. Mục tiêu và tiêu chí thành công

| # | Mục tiêu | Thành công khi |
|---|---|---|
| G1 | Module ước lượng khoảng cách vật từ 1 camera: `Z = f·H/h` với chiều cao prior **theo loại xe** (vehicle_type từ classifier yolo11s-cls của handoff) | Chạy được trên KITTI Object/Tracking, ra `Z`, `σ_Z` mỗi vật |
| G2 | Tốt hơn baseline ở **metric chính AbsRel** | Split ngày (leak-free), test: CI95 paired bootstrap của ΔAbsRel (ours − baseline tốt nhất) nằm hẳn < 0 |
| G3 | So paper trên KITTI | Bảng riêng theo protocol split paper (3712/3769, lớp Car), ghi rõ khác biệt GT và rò rỉ |
| G4 | Giải thích vì sao tốt hơn | Phân tích lỗi theo subtype, bin khoảng cách, truncation; ablation A/B/C |
| G5 | Ráp với Object + Lane của handoff, xuất 1 video mp4 đủ 3 module | Video KITTI Tracking có box+track+loại xe, lane, khoảng cách±σ, TTC, mức cảnh báo |
| G6 | Bài nộp role `khang` theo handoff | `gate_handoff.py --role khang` in `OVERALL READY` (hoặc báo đúng trạng thái + lý do) |
| G7 | Project cấu trúc AI chuẩn, maintain/scale được | Config-driven, test pass, không hardcode path/threshold |

**Ngoài phạm vi:** train lại detector/lane/classifier; sửa file đóng băng của handoff (`contracts/*`, `protocol/*.json`, `quan_provides/*`, `src/adas_baselines/contracts*.py`, `pipeline.py`, `runtime/lane_runtime.py`); đo latency chính thức (cần RTX 4060).

## 2. Bối cảnh (đã có)

- `adas-monocular` (đồ án cũ): size prior theo class (G1, MAE test v3 2.12 m), DisNet (1.82 m), UGR-Net (1.82 m), dense depth (3.4–3.9 m). Biến thể **S070–S100** dùng class xe *giả lập* đúng 70–100 % → MAE 1.28–0.95 m ⇒ giả thuyết: classifier loại xe thật sẽ hiện thực được phần lớn mức cải thiện này.
- Handoff Quân: YOLOv10s (BDD, 10 class) + ByteTrack + yolo11s-cls car {low, minibus_van, pickup, tall} (top-1 0.910) / truck (top-1 0.947); CLRNet-R18 ONNX; `adas_baselines.depth/lane` (size/ground cue, `fuse_range_cues`, `GeometricRangeFilter`, TTC, lane relation); runtime song song có `--fusion-hook`.
- Dữ liệu local: KITTI Object 7,481 ảnh (`03_KHANG_DEPTH_TTC/canonical/KITTI/Object`), KITTI Tracking 18 seq (`00_SHARED_INTEGRATION/canonical/KITTI/Tracking`), KITTI Depth val_selection, CARLA 0.9.16 giải nén tại `D:\` (wheel cp312).

## 3. Phương pháp

### 3.1 A — Type-aware size prior (hình học, model chốt ứng viên 1)
1. Với mỗi box xe: chạy classifier → vector xác suất `p_k` trên subtype `k`.
2. **Prior điều kiện theo dự đoán** (prediction-conditioned): `H_k, σ_k` = thống kê chiều cao 3D GT của các vật KITTI **train** mà classifier *dự đoán* là `k`. Nhầm lẫn của classifier (vd. SUV → low) được hấp thụ vào prior ⇒ tự hiệu chỉnh domain shift BDD→KITTI, không cần nhãn subtype trên KITTI.
3. Soft blend: `Z = f_y/h · Σ p_k H_k`; `σ_Z² = (f_y/h)² · [Σ p_k(σ_k² + H_k²) − (Σ p_k H_k)²] + (Z·σ_h/h)²` (mixture variance + nhiễu box).
4. Fallback: box < 48 px / conf thấp / class không phải car/truck → prior theo class (G1). Person/cyclist giữ prior theo class.
5. Cue width (yaw-adjusted, như `estimate_size_range`) chỉ dùng khi box không bị cắt; trộn inverse-variance với cue height.

### 3.2 B — A + hiệu chỉnh học (geometry-anchored residual)
- Target `r = log(Z_gt / Z_A)`; model nhỏ (MLP 2×32, ~2k params; đối chứng GBM) với feature: `h, w, w/h, y_bottom/H_img, x_center/W_img, truncated, occluded, p_k, class onehot, log Z_A`.
- Output `Z_B = Z_A · exp(r̂)`, σ từ head Laplace (NLL). Không nhìn pixel → nhẹ, ít overfit theo ngày (bài học từ Zhu&Fang trong đồ án cũ).
- Train g0 day_train, chọn HP trên g0 day_holdout, chọn model trên val g1, test g2+g3 **một lần**. Seeds 17/29/43, báo mean±std.

### 3.3 C — Fusion đa cue + temporal
- Inverse-variance fusion (`fuse_range_cues`, ngưỡng lệch 3σ) của: B, ground-contact (KITTI có calib; σ tăng ~Z² theo pitch), DAv2-S median-in-box-core (scale box sang độ phân giải depth map; bỏ nếu > 300 ms).
- `GeometricRangeFilter` mỗi track → range rate → `estimate_ttc` → `classify_warning`.
- Chỉ giữ C nếu cải thiện AbsRel val hoặc TTC val; nếu không, A/B là cue chính, C chỉ dùng cho TTC.

### 3.4 Baseline (cùng evaluator, cùng hàng)
G1 size prior theo class · DisNet (MLP 21k, train lại trên cùng split) · DAv2-S metric median-in-box (weights local `adas-monocular/third_party/...`) · Oracle-subtype (chia theo quantile chiều cao GT, như S100) = cận trên.

## 4. Dữ liệu và đánh giá

| Protocol | Ảnh | Box | GT | Mục đích |
|---|---|---|---|---|
| P-day (chính) | KITTI Object, split theo ngày g0/g1/g2+g3 (theo fx calib, như `protocol_v3.yaml`) | GT 2D box; + YOLOv10s box (match IoU ≥ 0.5) | `gt_nearest_m` = khoảng cách dọc tới góc gần nhất đáy box 3D | Claim "tốt hơn" |
| P-paper | KITTI Object split 3712/3769 (Chen et al. 3DOP), lớp Car | GT 2D box | như trên (+ ghi khác biệt với GT của Zhu&Fang; kiểm lại trong PDF khi implement) | Đặt cạnh số paper Zhu&Fang / DisNet, gắn nhãn "split rò rỉ" |
| P-ttc | KITTI Tracking val 0014–0017, test 0018–0020 | YOLO + ByteTrack | `label_02` location | TTC MAE, warning P/R |
| P-carla | CARLA 0.9.16 capture (tập test, không tune) | YOLO | actor geometry | FUS-03 |

- Subset xe: car/van/truck, truncation ≤ 0.3, occlusion ≤ 2 (như v3). Map class KITTI ↔ BDD trong config.
- Metric: **AbsRel (chính)**, MAE, RMSE, δ1<1.25, coverage; theo bin 0–10/10–20/20–30/30–50/>50 m và theo class/subtype. CI95 bootstrap 10,000 lần seed 17; so sánh paired trên common set.
- Leak check: assert không trùng drive/ngày giữa split (test tự động).

## 5. Tích hợp handoff + video

- Handoff repo thêm `Phân chia/Integration_Triet_Khang/khang/fusion_hook.py` (adapter mỏng gọi `geodepth`) + `khang/tests/`. Điền `fusion/size_prior_v1.json` (6 class + 6 vehicle_type, citation URL; số fit trên KITTI train, không trên CARLA).
- Chạy `parallel_perception.py --fusion-hook khang.fusion_hook:hook --source-fps 10` trên KITTI 0000–0003 → `track_range_risk.jsonl`, `depth_frames.jsonl` → submission → gate.
- Video: `geodepth.viz.render_video` đọc ảnh + `track_frames.jsonl` + `lane_frames.jsonl` + `track_range_risk.jsonl` → mp4 (box màu theo mức cảnh báo, `id·loại xe·Z±σ·TTC`, lane ego, panel trạng thái). Render offline từ JSONL nên không ảnh hưởng vòng real-time.

## 6. CARLA (FUS-03)
- Venv riêng Python 3.12 + wheel `carla-0.9.16-cp312`; `CARLA_ROOT` env var.
- `scripts/carla/capture_distance_gt.py`: spawn ego + NPC (Town01/Town10HD), camera RGB với K đã biết, ghi ảnh + GT khoảng cách từ bounding box actor (`gt_source="carla_actor_geometry"`).
- Chạy pipeline 3.11 trên ảnh capture → `distance_eval.json` (mask_median / box_core_median / box_full_median / fused). `tuned_on_this_set=false`.

## 7. Cấu trúc project

```
adas-geodepth/
  pyproject.toml          # package geodepth, deps pin, ruff/pytest config
  README.md
  .env.example            # KITTI_OBJECT_ROOT, KITTI_TRACKING_ROOT, HANDOFF_ROOT, CARLA_ROOT
  configs/
    data/kitti_object.yaml, kitti_tracking.yaml, carla.yaml, class_map.yaml
    method/a_size_prior.yaml, b_residual.yaml, c_fusion.yaml, baselines.yaml
    eval/p_day.yaml, p_paper.yaml, p_ttc.yaml
    video/kitti_demo.yaml
  src/geodepth/
    config.py             # load YAML + env, không path cứng
    data/                 kitti_object.py, kitti_tracking.py, splits.py
    perception/           vehicle_type.py (wrap yolo11s-cls), detections.py (đọc JSONL handoff / chạy YOLO)
    depth/                size_prior.py, residual.py, fusion.py, temporal.py, registry.py (method name → class)
    eval/                 metrics.py, bootstrap.py, tables.py
    viz/                  overlay.py, render_video.py
    integration/          handoff_hook.py (logic hook, adapter gọi vào đây)
  scripts/                prepare_kitti.py, classify_crops.py, fit_priors.py, train_residual.py,
                          evaluate.py, make_video.py, carla/capture_distance_gt.py, build_submission.py
  tests/                  test_size_prior.py, test_metrics.py, test_splits.py, test_hook_schema.py, ...
  reports/                geodepth_report.md, figures/, tables/
  outputs/                (git-ignored) runs/<timestamp>_<exp>/ — write-once, kèm config snapshot + sha256
  docs/specs/, docs/plans/
```
Method mới = 1 class + 1 YAML + đăng ký registry; dataset mới = 1 loader + 1 YAML (không sửa evaluator).

## 8. Report (`reports/geodepth_report.md`)
Kiến trúc module · dữ liệu & split · phương pháp A/B/C (công thức) · kết quả bảng P-day/P-paper/P-ttc/P-carla · ablation · **vì sao tốt hơn** (giảm phương sai chiều cao trong class; phân tích theo subtype/bin/truncation; ví dụ lỗi) · giới hạn · đề xuất dataset thêm (nuScenes, Waymo Open, Argoverse 2, KITTI-360 — có 3D box, GT range) · tái lập (lệnh + hash).

## 9. Kiểm thử và bằng chứng
- `pytest` toàn bộ `adas-geodepth/tests` + `gates/tests` + `khang/tests`; ruff.
- Unit: công thức Z/σ (case tay), mixture variance, metric trên vector biết trước, split không rò, hook trả row qua schema `track_range_risk_v1`, fail-closed (stale/null).
- Mọi số trong report lấy từ file JSON trong `outputs/` (đường dẫn + hash ghi trong report).

## 10. Rủi ro
| Rủi ro | Xử lý |
|---|---|
| Classifier domain shift BDD→KITTI | Prior điều kiện theo dự đoán (3.1.2) + soft blend; báo coverage |
| Không thắng baseline | Báo trung thực; vẫn nộp ablation; thử B/C; không đổi metric sau khi xem test |
| GT Zhu&Fang khác GT của mình (LiDAR vs 3D box) | Ghi rõ trong bảng P-paper; không claim so trực tiếp tuyệt đối |
| Split file 3712/3769 không có local | Tải file split công khai (xin phép trước khi tải) |
| CARLA không chạy được (GPU/driver) | FUS-03 báo INCOMPLETE kèm lý do, không bịa số |
| Ổ C còn 12 GB | Venv + outputs + cache đặt trên D |
