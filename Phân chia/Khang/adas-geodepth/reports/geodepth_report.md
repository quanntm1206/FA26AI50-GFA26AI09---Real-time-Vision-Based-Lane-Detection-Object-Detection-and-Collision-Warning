# GeoDepth — Ước lượng khoảng cách xe từ 1 camera bằng tam giác đồng dạng + phân loại loại xe

Ngày: 2026-10-08 · Tác giả: Khang · Repo: `adas-geodepth` (nhánh `feat/geodepth`) · Spec: `docs/specs/2026-10-08-geodepth-design.md` · Plan: `docs/plans/2026-10-08-geodepth-plan.md`

## 0. Tóm tắt

- **Metric chính: AbsRel** = trung bình |Ẑ − Z| / Z trên từng vật. Lý do chọn: mọi paper KITTI đều báo AbsRel, metric không bị xe ở xa chi phối, và tỉ lệ thẳng với sai số TTC (TTC = Z / v).
- **Model chốt** (cố định trên val *trước* khi mở test): **B-shape**.
  - Bước 1, neo hình học: dùng tam giác đồng dạng `Z_A = f_y · H / h`, với chiều cao H lấy theo **loại xe** mà classifier dự đoán.
  - Bước 2, hiệu chỉnh: một MLP nhỏ (1,506 tham số × 3 seed) học phần hiệu chỉnh `log(Z / Z_A)` chỉ từ **hình dạng box đã chuẩn hoá theo intrinsics** (h/f_y, w/f_x, đường chéo, tỉ lệ cạnh, chạm mép) và xác suất loại xe.
- **Kết quả trên test leak-free** (KITTI Object, split theo ngày ghi hình, n = 2,776 xe, test mở 1 lần):
  - AbsRel **0.0730** (model chốt nghiên cứu, ngưỡng loại xe 24 px) và **0.0709** (cùng kiến trúc, ngưỡng 48 px như runtime).
  - So với DisNet 0.0920: giảm **21% / 23%**. Paired bootstrap CI95 của ΔAbsRel là [−0.0208, −0.0170] / [−0.0230, −0.0192], hoàn toàn dưới 0.
  - **Đúng hàm đang chạy trong runtime** (loại xe top-1 + ngưỡng conf, prior trong `size_prior_v1.json`; đo parity §4.1): AbsRel **0.0769**, vẫn thắng DisNet −0.0150 [−0.0168, −0.0132].
  - So với tam giác đồng dạng thuần theo class (G1) 0.1017: giảm 30%.
  - Thắng ở **mọi** khoảng cách, từ 0–10 m đến > 50 m.
- **Tích hợp:** ráp với Object (YOLOv10s + ByteTrack + classifier loại xe) và Lane (CLRNet) của handoff qua `--fusion-hook`, chạy song song real-time.
  - Gate `gate_handoff.py --role khang`: **OVERALL READY {PASS: 6}**.
  - Video 3 module: `outputs/20261007T220518Z_video/geodepth_demo.mp4` (1,038 frame, KITTI Tracking 0000–0003).
- **Cơ chế thật sự của cải tiến** (ablation trên val, §6): phần lớn mức cải thiện đến từ **residual học trên neo hình học, dùng feature bất biến với intrinsics**, chứ không phải từ prior loại xe.
  - Loại xe giúp rõ cho phương pháp tam giác đồng dạng **thuần**: A so với G1, −7.6% AbsRel trên test, có ý nghĩa thống kê. Riêng loại minibus/van: 0.337 → 0.200.
  - Khi đã có residual nhìn hình dạng box, thông tin loại xe gần như dư thừa.

## 1. Kiến trúc module

```
ảnh ─► YOLOv10s + ByteTrack (handoff) ─► box, track_id, broad_class
   └─► yolo11s-cls car/truck (handoff) ─► vehicle_type + xác suất
                │
                ▼
  [A] Z_A = f_y·H(type)/h_px   (H, σ_H: prior theo loại xe dự đoán, fit trên KITTI train)
  [B] Z_B = Z_A·exp(MLP(shape features, type probs))   (Laplace NLL → σ từng vật)
  ground-contact cue (tia qua đáy box, cần calib)  ·  DAv2 median trong box (báo cáo, không fuse)
                │  fuse_range_cues (inverse-variance, lệch > 3σ → abstain)
                ▼
  Kalman theo track (GeometricRangeFilter) ─► TTC (hồi quy tuyến tính) ─► quan hệ làn (CLRNet → mặt đường) ─► mức cảnh báo
                ▼
  track_range_risk_v1 (JSONL)  ─►  render video
```

Code (package `geodepth`):

| Thư mục | Vai trò |
|---|---|
| `src/geodepth/data/` | Loader KITTI Object/Tracking, GT (góc gần nhất đáy box 3D), split ngày / split paper, hình học CARLA |
| `src/geodepth/perception/` | Wrapper classifier loại xe (đúng crop/imgsz của runtime), luật vehicle_type của runtime, Depth Anything V2 |
| `src/geodepth/depth/` | Registry method: `g1_class_prior`, `a_type_prior`, `disnet`, `dav2_box_median`, `b_residual` (pixel/camera/shape), `ensemble`, `c_fusion` |
| `src/geodepth/eval/` | AbsRel/MAE/RMSE/δ1 theo bin, paired bootstrap, evaluator dùng chung (common set), GT TTC |
| `src/geodepth/integration/` | `FusionEngine` cho hook runtime, export size_prior_v1, đóng gói bài nộp |
| `src/geodepth/viz/` | Overlay 3 module + render mp4 |
| `configs/` | Mọi path qua env var (`.env.example`), mọi method/eval là YAML; thêm method mới = 1 class + 1 dòng YAML |

Mọi run ghi vào `outputs/<UTC>_<tên>/` (write-once); `configs/runs.yaml` ghi run nào là đầu vào của bước sau.

## 2. Dữ liệu và protocol

| Protocol | Dữ liệu | Box | GT | Dùng để |
|---|---|---|---|---|
| **P-day** (chính) | KITTI Object 7,481 ảnh; split theo nhóm calib = ngày ghi hình: g0 (fx 721.54) train 5,452 frame + holdout 605; g1 (fx 707.05) val 770; g2+g3 (fx 718.34/718.86) test 654 | GT 2D | khoảng cách dọc tới góc gần nhất của đáy box 3D | claim "tốt hơn" |
| P-paper | split 3DOP 3,712 / 3,769 (tải từ second.pytorch), lớp Car | GT 2D | như trên | đặt cạnh số paper |
| Runtime | KITTI Tracking 0000–0003, 0018–0020 | YOLOv10s + ByteTrack, real-time 10 fps | label_02 (cùng định nghĩa) | end-to-end, TTC |
| CARLA | 0.9.16 Town10HD_Opt, seed 17, 300 frame, camera giống KITTI (1242×375, fov 81.4°) | YOLOv10s | hình học actor (đáy box) | FUS-03 |

- Subset chấm: Car/Van/Truck, truncation ≤ 0.3, occlusion ≤ 2 → val n = 692, test n = 2,776.
- Phân bố theo bin trùng **chính xác** protocol v3 của đồ án cũ (`adas-monocular/configs/depth_ttc/objdist/protocol_v3.yaml`): val 37/116/243/219/77, test 184/713/776/856/247.
- Split chuẩn của KITTI rò rỉ ngày ghi hình (audit của đồ án cũ: 53% frame). Vì vậy claim chính dùng P-day.

## 3. Phương pháp

**G1 — tam giác đồng dạng theo class.** `Z = f_y·H_c/h`, `σ_Z = Z·√((σ_H/H)² + (σ_px/h)²)`. H_c, σ_H là thống kê chiều cao 3D trên train: car 1.588 ± 0.267 m (gộp Car+Van, vì detector BDD không có lớp van), truck 3.21 ± 0.41 m.

**A — tam giác đồng dạng theo loại xe (prior điều kiện theo dự đoán).**
- Classifier yolo11s-cls của handoff chạy trên crop KITTI. Crop pad 8%, imgsz 224, giống runtime.
- Với mỗi nhãn **dự đoán** k, H_k và σ_k là chiều cao 3D thật của các vật train mà classifier gán nhãn k. Nhờ vậy nhầm lẫn của classifier khi chuyển miền BDD → KITTI được hấp thụ sẵn vào prior, không cần nhãn loại xe trên KITTI.
- Soft blend: `H = Σ p_k H_k`, `σ_H²` = phương sai hỗn hợp. Box < 48 px (hoặc 24 px ở biến thể) → quay về G1.

**B — residual neo hình học (model chốt dùng feature `shape`).**
- `Z_B = Z_A·exp(r̂)`, với r̂ dự đoán `log(Z_gt/Z_A)` từ 5 feature hình học: `log(h/f_y)`, `log(w/f_x)`, `log(đường chéo/f)`, `w/h`, `chạm mép`. Cộng thêm `log Z_A`, 4 xác suất car-head và 1 cờ có/không loại xe.
- MLP 2×32 GELU, loss Laplace NLL (ra σ từng vật), AdamW, early stop trên holdout. Ensemble 3 seed = trung bình log-range.
- **Chỉ dùng thứ quan sát được lúc chạy**: không dùng truncation/occlusion GT. Cờ "chạm mép ảnh" thay cho truncation.

**C — fusion:** inverse-variance của B với cue ground-contact (+ DAv2 tuỳ chọn), ngưỡng lệch 3σ.

**Baseline cùng evaluator:** G1, DisNet (Haseeb et al. 2018; MLP 3×100 trên 1/kích thước box chuẩn hoá + kích thước class; ensemble 3 seed), DAv2-S metric median trong lõi box.

## 4. Kết quả chính — P-day TEST (mở 1 lần, n = 2,776)

Nguồn: `outputs/20261007T212820Z_eval_p_day_final_rt48_test/` và `outputs/20261007T213505Z_eval_p_day_final_test/` (`results.json`, `tables.md`, `predictions.jsonl`). Marker mở test: `outputs/TEST_OPENED.json`.

| Method | AbsRel ↓ | MAE (m) ↓ | RMSE (m) ↓ | δ1 ↑ | Δ AbsRel vs DisNet [CI95] |
|---|---|---|---|---|---|
| **B-shape ens, loại xe ≥ 48 px (offline)** | **0.0709** | **2.09** | 3.32 | 0.937 | **−0.0211 [−0.0230, −0.0192]** |
| **B-shape ens, loại xe ≥ 24 px (model chốt)** | **0.0730** | 2.15 | **3.31** | 0.943 | **−0.0189 [−0.0208, −0.0170]** |
| C = B-shape + ground cue | 0.0769 | 2.25 | 3.33 | 0.970 | −0.0151 [−0.0174, −0.0128] |
| DisNet ens | 0.0920 | 2.56 | 3.64 | 0.918 | — |
| A loại xe ≥ 48 px | 0.0939 | 2.98 | 5.07 | 0.897 | +0.0020 [−0.0002, 0.0041] |
| A loại xe ≥ 24 px | 0.0979 | 3.07 | 4.94 | 0.889 | +0.0060 |
| G1 theo class | 0.1017 | 3.11 | 5.24 | 0.876 | +0.0097 |
| B-camera ens (bị loại trên val) | 0.1196 | 3.46 | 4.58 | 0.918 | +0.0276 |
| DAv2-S median lõi box | 0.2942 | 7.92 | 9.76 | 0.342 | +0.2022 |
| *B-pixel ens (bị loại trên val, xem §7)* | *0.0558* | *1.69* | *2.55* | *0.995* | *−0.0362* |

AbsRel theo khoảng cách GT (bản ≥ 48 px):

| Method | 0–10 | 10–20 | 20–30 | 30–50 | > 50 m |
|---|---|---|---|---|---|
| G1 | 0.1115 | 0.0934 | 0.0915 | 0.0983 | 0.1616 |
| A | 0.0806 | 0.0820 | 0.0853 | 0.0951 | 0.1614 |
| DisNet | 0.0925 | 0.0982 | 0.0955 | 0.0843 | 0.0889 |
| **B-shape (ours)** | **0.0578** | **0.0680** | **0.0700** | **0.0738** | **0.0814** |

![AbsRel theo khoảng cách](figures/absrel_by_bin_eval_p_day_final_rt48_test.png)
![Dự đoán vs GT](figures/scatter_eval_p_day_final_rt48_test.png)

So sánh thêm trên test (post-hoc, nhưng giữa các method đã khai báo trước): A vs G1 ΔAbsRel −0.0077 [−0.0092, −0.0063]; B vs G1 −0.0308 [−0.0335, −0.0281].

### 4.1 Parity với runtime (đo sau review, `outputs/20261007T215831Z_runtime_parity/parity.json`)

Offline, B nhận đủ softmax 4 lớp và prior điều kiện theo dự đoán. Runtime handoff chỉ đưa vào top-1 `vehicle_type` (box ≥ 48 px, conf ≥ 0.7 với car / ≥ 0.6 với truck), còn prior lấy từ `size_prior_v1.json`. Tôi đưa box GT + `vehicle_type` theo đúng luật runtime qua `FusionEngine._size_cue`, chấm trên cùng 2,776 vật:

| | AbsRel | MAE (m) | δ1 |
|---|---|---|---|
| B-shape ens 48 offline | 0.0709 | 2.09 | 0.937 |
| **Size cue của hook (hàm được triển khai)** | **0.0769** | 2.19 | 0.924 |
| DisNet ens | 0.0920 | 2.56 | 0.918 |

- Runtime − offline: +0.0061 [+0.0046, +0.0075]. Đây là cái giá của việc mất thông tin softmax và phải dùng prior gộp.
- Runtime − DisNet: −0.0150 [−0.0168, −0.0132]. Bản triển khai vẫn tốt hơn có ý nghĩa thống kê.
- Đây là phép đo post-hoc trên một model đã chọn; nó không dùng để chọn lại model.

## 5. So với paper (P-paper: split 3DOP, lớp Car, n = 12,545)

Nguồn: `outputs/20261007T213347Z_eval_p_paper_val/`.

| Method | AbsRel | RMSE (m) | δ1 | Ghi chú |
|---|---|---|---|---|
| **B-shape ens (ours)** | **0.0585** | 2.51 | 0.978 | train lại trên paper-train |
| DisNet ens (tái lập, cùng protocol) | 0.0627 | 2.44 | 0.984 | Δ AbsRel ours − DisNet = −0.0042 [−0.0050, −0.0034] |
| G1 | 0.0710 | 3.05 | 0.983 | |
| A (≥ 24 px) | 0.0721 | 3.15 | 0.976 | |
| Zhu & Fang ICCV 2019, enhanced VGG16 (paper) | 0.161 | 3.580 | 0.848 | số trích từ paper |
| Zhu & Fang, base VGG16 (paper) | 0.150 | 3.946 | 0.846 | |
| DisNet (tái hiện trong DistFormer, CVIU 2025) | 0.265 | 6.17 | 0.702 | |

Đọc bảng này cẩn thận:
1. **GT khác nhau.** Zhu & Fang lấy phân vị 10% depth của các điểm LiDAR rơi trong box 3D (§3 của paper). Mình không có Velodyne cho KITTI Object nên dùng góc gần nhất của đáy box 3D. Hai định nghĩa cùng chỉ mặt gần của xe nhưng không trùng nhau.
2. **Split rò rỉ.** Split 3DOP là ngẫu nhiên theo frame, nên rò rỉ ngày ghi hình.
3. **Box GT** — giống paper.

Vì vậy chỉ kết luận được như sau. **Trong cùng protocol**, ours tốt hơn DisNet tái lập; ours tốt hơn G1 khoảng 18%. Còn khoảng cách lớn so với số paper (0.0585 vs 0.150) **không** được coi là bằng chứng ours tốt gấp 2.5 lần: DisNet tái lập của mình đạt 0.0627, trong khi DistFormer báo 0.265 cho cùng DisNet. Điều đó cho thấy protocol và GT ảnh hưởng tới con số mạnh hơn bản thân method.

## 6. Vì sao tốt hơn — cơ chế (ablation trên VAL, n = 692)

Nguồn: `outputs/20261007T214153Z_eval_p_day_ablation_val/`, cùng các vòng R1–R4 trong `reports/logs/research_log.md`.

| Biến thể B-shape (ensemble 3 seed) | Neo | Feature loại xe | AbsRel val |
|---|---|---|---|
| full (model chốt) | A (loại xe) | có | 0.0488 |
| bỏ feature loại xe | A | không | 0.0484 |
| neo theo class | G1 | có | 0.0493 |
| không thông tin loại xe nào | G1 | không | 0.0498 |
| *DisNet ens* | — | — | *0.0603* |

Bốn biến thể khác nhau ≤ 0.0015, CI95 đều chứa 0. Cả 4 thắng DisNet khoảng 0.011. Từ đó tách được 4 điểm:

1. **Neo hình học + học phần dư thay vì học cả khoảng cách.**
   - Tam giác đồng dạng đã giải đúng phần vật lý `Z ∝ 1/h`. MLP chỉ còn phải sửa một hệ số nhỏ `log(Z/Z_A)`, cỡ ±10–20%.
   - Bài toán nhỏ hơn và ít phụ thuộc phân bố khoảng cách của tập train, nên tổng quát hoá sang ngày ghi hình khác tốt hơn so với DisNet, vốn học trực tiếp `log Z`.
   - Ở 0–10 m, B giảm AbsRel từ 0.093 (DisNet) xuống 0.058 trên test.
2. **Dùng nhiều phép đo kích thước để triệt nhiễu lượng tử pixel.**
   - Ở > 30 m, box chỉ cao 15–25 px, nên sai 1–2 px là lệch 5–10%. G1/A chỉ dùng chiều cao, dẫn tới AbsRel 0.16 ở > 50 m trên test.
   - Residual nhìn thêm width, đường chéo và tỉ lệ cạnh, nên trung bình được nhiễu đó. Đây cũng là lý do DisNet mạnh ở xa. B đạt 0.081 so với DisNet 0.089 ở > 50 m.
3. **Bất biến với intrinsics, và bỏ feature vị trí dọc.**
   - DisNet chuẩn hoá theo **kích thước ảnh**, nên khi f_y đổi giữa các ngày (721 → 707 → 718) nó lệch có hệ thống khoảng 2%. B chuẩn hoá theo f_x, f_y. Có test kiểm tính bất biến: `tests/test_residual.py::test_shape_features_invariant_to_focal_length`.
   - Các feature vị trí dọc (y2 − c_y)/f_y, tức tia chạm mặt đường, là cue mạnh nhất *trong cùng một ngày*, nhưng **không chuyển được** sang ngày khác vì pitch và độ cao lắp camera thay đổi.
   - Bằng chứng: B-camera (có vị trí dọc) đạt 0.136–0.154 trên val và 0.120 trên test. C (thêm ground cue) trên val tệ hơn B. Ground cue trên KITTI Tracking 0018–0020 có AbsRel 0.76.
   - Đây đúng là failure mode IPM (sai số ~Z² theo pitch) mà literature và đồ án cũ (IPM MAE 6.41 m) đã mô tả.
4. **Loại xe giúp ở đâu.**
   - Với tam giác đồng dạng **thuần**, A hơn G1 có ý nghĩa thống kê (test −0.0077). Theo từng loại xe dự đoán (test):

| Loại xe dự đoán (n) | G1 | A | B | DisNet |
|---|---|---|---|---|
| minibus_van (114) | 0.337 | 0.200 | **0.132** | 0.243 |
| low (607) | 0.076 | 0.065 | **0.056** | 0.082 |
| tall (498) | 0.094 | 0.097 | **0.084** | 0.095 |
| single_unit_truck (19) | 0.210 | 0.211 | **0.118** | 0.163 |
| không có loại (< 48 px, 1,514) | 0.094 | 0.094 | **0.066** | 0.081 |

   - Prior theo loại xe sửa mạnh nhất cho xe Van, vốn bị gộp vào class `car` cao 1.59 m. Nhưng độ phân tán chiều cao trong mỗi nhóm dự đoán chỉ giảm nhẹ: low 0.203 m, tall 0.250 m, so với cả class 0.250 m (hình dưới). Với classifier train trên BDD, ranh giới low/tall chưa tách được chiều cao thật trên KITTI.
   - Khi residual đã thấy tỉ lệ cạnh box, mà tỉ lệ này vốn mang phần lớn thông tin thân xe, thì thông tin loại xe trở nên gần như dư thừa (ablation bên trên).

![Độ phân tán chiều cao trong từng nhóm prior](figures/height_spread_by_type.png)

## 7. Quy trình nghiên cứu và các biến thể đã thử (trung thực)

- Mọi lựa chọn đều làm trên **val**. Test mở **1 lần** cho 2 config đã khai báo trước (`p_day_final`, `p_day_final_rt48`).
- Các biến thể đã thử trên val: A soft/hard, A24; B-pixel ×3; B-camera ×3 + ens; B-shape ×3 + ens (×2 ngưỡng loại xe); C; DisNet ×3 + ens; 4 biến thể ablation. Vì thử nhiều biến thể nên có rủi ro chọn quá khớp với val. Test tách biệt chính là để đo lại rủi ro này, và kết quả test xác nhận claim.
- Plan ban đầu giới hạn 3 cải tiến. Tôi nới giới hạn (ghi trong research_log, mục R3) vì mục tiêu là "nghiên cứu đến khi tốt hơn". Quy tắc chỉ chọn trên val và mở test 1 lần vẫn giữ nguyên.
- **Kết quả bất ngờ trên test:** B-pixel ensemble đạt 0.0558, tốt hơn model chốt. Nó **không** được claim, vì chọn nó bây giờ là chọn theo test.
  - Giải thích hợp lý: camera của các ngày test (f_x ≈ 718) gần với train (721.5) hơn ngày val (707, c_y lệch 7.7 px). Vì vậy feature pixel chuyển được sang test, còn trên val thì dao động mạnh (0.063–0.076 tuỳ seed).
  - B-shape bất biến với intrinsics nên an toàn hơn khi camera thay đổi, mà điện thoại/dashcam của nhóm chắc chắn khác KITTI. Đổi lại, nó kém hơn khi camera giống train.
  - Đây là đánh đổi cần kiểm tiếp trên dữ liệu camera của nhóm.
- Ngưỡng loại xe 24 px: giúp trên val (0.0506 → 0.0488) nhưng không giúp trên test (0.0709 → 0.0730).

## 8. Tích hợp pipeline đầy đủ

- `khang/fusion_hook.py` trong repo handoff là adapter 1 dòng, trỏ tới `geodepth.integration.handoff_hook.hook`.
- Mỗi row gồm: cue size (A + B ensemble ≥ 48 px, export `outputs/20261007T213100Z_export_b_shape_ens_48`), cue ground-contact, cue DAv2 lõi/toàn box (chỉ báo cáo), fuse, Kalman theo track, TTC, quan hệ làn, mức cảnh báo.
- Luật fail-closed: cue stale > 300 ms bị bỏ; cue lệch > 3σ → abstain; track tái xuất hiện → reset; range Kalman ≤ 0 → reset (bug này đã gây 4 `FUSION_HOOK_ERROR` trên seq 0001, đã sửa và có regression test); lane không hợp lệ → UNKNOWN; cảnh báo chỉ phát khi in_ego_path = true.

**End-to-end, real-time 10 fps** (box YOLO, không dùng box GT; sau các fix review; `outputs/20261007T220500Z_ttc_eval_final2_0000_0003`, `outputs/20261007T220501Z_ttc_eval_ttc2_test_0018_0020`):

| | 0000–0003 (**cùng ngày/camera với train**, fx 721.54) | 0018–0020 (**ngày test**, leak-free) |
|---|---|---|
| `FUSION_HOOK_ERROR` | 0 | 0 |
| AbsRel size cue / ground / DAv2 lõi (mỗi cue trên tập nó trả lời) | 0.121 / 0.156 / 0.325 | 0.108 / 0.761 / 0.462 |
| **AbsRel fused / sau Kalman** | **0.087 / 0.093** | **0.141 / 0.147** |
| MAE sau Kalman theo class | Car 2.09 m · Van 2.71 · Truck 5.49 · Ped 0.20 · Cyclist 1.26 | Car 3.52 · Van 5.91 · Truck 4.69 · Ped 1.55 · Cyclist 3.61 |
| TTC MAE (GT TTC ≤ 10 s) | 2.96 s (n = 2,334) | 3.34 s (n = 4,522) |
| Warning P / R (GT proxy: \|lateral\| ≤ 1.5 m) | 0 / 0 (8 GT warning) | 0.18 / 0.19 (21 GT warning) |

- Trên ngày test 0018–0020, **fused (0.141) kém hơn size cue đứng riêng (0.108)**. Nguyên nhân: ground cue sai nặng (0.76), vì pitch/độ dốc đường khác calib phẳng.
- Điều này khớp với bằng chứng có từ trước khi mở test: trên val, C (thêm ground) kém hơn B, và trên test object C cũng kém hơn B.
- Tôi **không** đổi cấu hình theo số của các sequence test này. Đề xuất cho bản sau: tắt fuse ground cue (config `use_ground` / σ ground rất lớn) cho tới khi có ước lượng chân trời/pitch online (Park & Hwang 2014).
- Cột 0000–0003 được đo trên đúng ngày/camera mà prior, DisNet và B được train, nên là số lạc quan. Số end-to-end leak-free là cột 0018–0020.

**CARLA FUS-03** (`outputs/20261007T220427Z_carla_eval/distance_eval.json`; 300 frame, 459 vật được detector bắt, recall 0.82; không tune gì trên tập này):

| | n | AbsRel | MAE (m) |
|---|---|---|---|
| mask_median (mask oracle CARLA + DAv2) | 459 | 0.166 | 5.47 |
| box_core_median (DAv2) | 459 | 0.162 | 5.42 |
| box_full_median (DAv2) | 459 | 0.178 | 5.70 |
| **fused (ours)** | 454 | **0.108** | **4.52** |

**Gate (chạy lại sau fix review):** `ART-01 PASS · ENV-01 PASS · DEP-01 PASS (327 depth frames) · FUS-01 PASS · FUS-02 PASS (6,664 row, 342 track) · FUS-03 PASS` → **OVERALL READY** (`reports/logs/gate_khang.txt`). Bài nộp: `outputs/20261007T220514Z_submission_khang/`.

**Video** `outputs/20261007T220518Z_video/geodepth_demo.mp4`:
- Gồm KITTI 0000–0003, 10 fps, 978 frame cảnh + title card; 4 frame bị runtime bỏ (đang bận) được ghi rõ trên hình.
- Box màu theo mức cảnh báo; nhãn `#id lớp/loại_xe Z±σ m TTC s`; lane ego màu xanh; panel trạng thái trên cùng.

![Frame video](figures/video_frame_0120.png)
![Frame video](figures/video_frame_0400.png)

## 9. Giới hạn

- **TTC và cảnh báo còn yếu end-to-end** (TTC MAE ~3 s; P/R cảnh báo thấp). Nguyên nhân:
  - Nhiễu khoảng cách từ box YOLO giữa các frame.
  - Kalman dùng gia tốc mặc định của handoff.
  - GT cảnh báo chỉ là proxy theo lateral.
  - Lane CLRNet chỉ được kiểm trên CULane; handoff đã ghi nhận nó báo ego-lane giả trên KITTI.
  - Study cũ đạt 0.65 s là trên box GT, 0–30 m. Hướng sửa: TTC theo tốc độ phình của box (Dagan 2004), và tune Kalman trên các seq train 0000–0012.
- **Ground cue** chỉ đáng tin khi pitch và mặt đường khớp calib. Trên 0018–0020 nó làm fused kém hơn size cue (0.141 so với 0.108); xem §8 về đề xuất tắt nó.
- **Fix sau final review** (đều có regression test):
  - residual B chỉ áp cho car/truck (trước đó áp nhầm lên pedestrian/cyclist; sửa xong, size cue trên 0018–0020 từ 0.211 xuống 0.108);
  - prior `pickup` chỉ lấy từ car head (trước đó truck bị gán pickup thì Z lệch khoảng −33%);
  - box bị cắt mép dùng prior class, σ × 2 và reason `SIZE_BOX_TRUNCATED`;
  - một detection lỗi không làm mất cả frame.
- **Prior** `bus`/`motorcycle` lấy từ trung bình nuScenes (KITTI không có 2 class này), σ là **giả định** 10% chiều cao. `bicycle` lấy từ KITTI Cyclist, gồm cả người lái, có thể không khớp quy ước box `bicycle` của BDD (trên runtime 0000 lệch +17%).
- Domain BDD → KITTI của classifier: ~55% box xe < 48 px nên không có loại xe ở runtime.
- Mọi số latency/FPS là PROVISIONAL (RTX 5060 Ti, chưa đo trên RTX 4060 theo yêu cầu INT-01).

## 10. Đề xuất dataset thêm

| Dataset | Có gì cho bài toán này | Dùng để |
|---|---|---|
| nuScenes (nuscenes.org) | 6 camera + LiDAR + box 3D, calib theo từng scene, đêm/mưa | kiểm bất biến camera (intrinsics khác KITTI), class bus/motorcycle thật cho prior |
| Waymo Open Dataset (waymo.com/open) | 5 camera, box 3D, nhiều thành phố | tổng quát hoá theo miền, xe ở xa > 50 m |
| Argoverse 2 (argoverse.org) | 7 camera vòng + stereo, box 3D 26 class | TTC theo track dài, loại xe chi tiết |
| KITTI-360 (cvlibs.net/datasets/kitti-360) | cùng xe/camera với KITTI, chuỗi dài, nhãn 3D | protocol leak-free theo chuỗi, TTC |
| Video dashcam của nhóm (tự calib) | đúng camera triển khai | chốt giữa B-shape và B-pixel (§7) |

(Đây là thông tin tham khảo: chưa kiểm license và điều kiện tải của từng dataset trong phiên này.)

## 11. Tái lập

```bash
# env: .env.example (KITTI_OBJECT_ROOT, KITTI_TRACKING_ROOT, HANDOFF_ROOT, HANDOFF_MODELS, CARLA_ROOT, GEODEPTH_OUTPUTS, HF_HOME)
python scripts/prepare_kitti.py                                   # bảng object + split (val 692 / test 2776)
python scripts/classify_crops.py                                  # loại xe >= 48 px
python scripts/classify_crops.py --min-box-height 24              # loại xe >= 24 px
python scripts/fit_priors.py && python scripts/build_size_prior_json.py
python scripts/cache_dense_depth.py                               # DAv2
python scripts/evaluate.py --eval-config configs/eval/p_day_r4_min24.yaml --split val
python scripts/evaluate.py --eval-config configs/eval/p_day_final.yaml --split test        # mở test 1 lần
python scripts/evaluate.py --eval-config configs/eval/p_day_final_rt48.yaml --split test
python scripts/evaluate.py --eval-config configs/eval/p_paper.yaml --split val
python scripts/evaluate.py --eval-config configs/eval/p_day_ablation.yaml --split val
python scripts/export_residual.py --eval-config configs/eval/p_day_final_rt48.yaml --label b_shape_ens_48
python scripts/run_parallel.py --seq 0000 --tag final2 --residual-key export_b_shape_ens_48    # ... 0001-0003; 0018-0020 --tag ttc2
python scripts/evaluate_ttc.py --runs outputs/*_par_000?_final2 --name final2_0000_0003
python scripts/eval_runtime_parity.py
<carla venv> scripts/carla/capture_distance_gt.py --out outputs/<stamp>_carla_capture       # cần CarlaUE4 đang chạy
python scripts/carla/eval_carla.py --capture outputs/<stamp>_carla_capture
python scripts/build_submission.py --tag final2 --gate-env <gate_env.json>
python "<handoff>/Phân chia/Integration_Triet_Khang/gates/gate_handoff.py" --role khang --submission <sub> --out <sub>.gate_report.json
python scripts/make_video.py && python scripts/make_figures.py --eval-key eval_p_day_final_rt48_test
```

Kiểm thử: `pytest` → 80 passed (geodepth); `gates/tests + khang/tests` → 101 passed, 5 skipped.
