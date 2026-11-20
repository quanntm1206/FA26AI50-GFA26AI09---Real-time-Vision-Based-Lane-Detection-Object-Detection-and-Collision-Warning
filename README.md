# Distance_TTC_v2 — Khoảng cách và TTC theo vật từ 1 camera (module của Khang, FA26AI71)

Module nhận **box + lớp** từ detector (D1 = YOLOv8s của Quân) và trả **khoảng cách Z (m)** và **thời gian tới va chạm TTC (s)** cho
từng vật, rồi mức cảnh báo Safe / Warning (≤ 2,7 s) / Critical (≤ 1,5 s). Có 2 họ phương pháp, chọn bằng config của pipeline
(`ADAS_Pipeline_v1`, khoá `range.method`, `ttc.method`):

| Module | Chế độ `math` (toán / hình học, không train) | Chế độ `model` (học máy nhẹ, chạy điện thoại) |
|---|---|---|
| Khoảng cách | **D5** — D4 + Kalman ln Z theo track | **L1** — head dư v11 (ensemble 3 seed, backbone int8) trên nền FUc (ONNX 10 MB, ~2,3 ms/vật) |
| TTC | **T3** — EKF-h + cue scale từ điểm KLT (~1,9 ms/vật) | **EKF-h + cue OX-M** (gap 1 và 2; ONNX int8 1,4 MB, ~2,6 ms/cặp) |

Chế độ `model` = model học tốt nhất của mỗi module **trên Argoverse 2** (bảng dưới), theo yêu cầu 2026-11-21. Chọn **sau** khi đã thấy kết
quả Argoverse 2 (hậu kiểm trên tập test) → số AV2 của L1 / OX-M là lạc quan; không còn tập test sạch cho lựa chọn này. Hai model đã
qua luật khoá trước (L2-int8, T-M/OX-S) vẫn có trong code (`dtt.v13.online`, `depth.model: l2`, `ttc.model.cue: oxs`) nhưng không nằm trong bundle.

Đọc thêm: khoá luận `report/khoa_luan.md` (Phụ lục J = v12, Phụ lục K = v13) · bảng so paper `results/v12/best_vs_paper.md` ·
bảng v13 `results/v13/tables.md` · lịch sử README cũ `docs/HISTORY.md` · tái lập `REPRODUCE.md`.

## 1. Phương pháp — bậc thang từ tam giác đồng dạng

Mỗi bậc chỉ đổi 1 thứ so với bậc trước, chọn tham số chỉ trên KITTI, rồi chấm **1 lần** trên tập ngoài để biết cải tiến là
**accuracy** (giữ được trên camera / thành phố khác) hay **repetition** (chỉ khớp dữ liệu đã chỉnh).

### Khoảng cách

| Bậc | Ý tưởng | Công thức / kiến trúc |
|---|---|---|
| D0 | Tam giác đồng dạng (Tomas 2023) | `Z = f·H/h`, H = chiều cao lớp theo sách |
| D1 | Mốc mặt gần | H fit theo mặt gần nhất của xe (V2-M, `protocols/priors_near_v2m.json`) |
| D2 | + cue tiếp đất | `Z_g = f·h_cam/(y2 − y_hor)`, offset tự hiệu chỉnh theo camera bằng trung vị trên detection (không nhãn); gộp với D1 theo log nghịch đảo phương sai (FUc) |
| D3 | Horizon từ làn | điểm tụ 2 làn ego (CLRNet) thay `c_y` — **không có lợi trên KITTI, loại** |
| D4 | Box cắt mép | box chạm biên ảnh → bias/σ riêng cho cue chiều cao, thêm cue bề rộng |
| D5 | Kalman theo track | HybridEKF trạng thái [ln scale, 1/TTC, c], đo ln Z từ D4 |
| L1 | Head dư v11 | MobileNetV4-S crop + vector hình học → `Z = Z_D2·exp(r̂)` |
| L2 | Head dư **bất biến camera** | input chuẩn hoá theo f và horizon; augment tiêu cự / pitch / chiều cao camera khi train; nền D4 |

### TTC

| Bậc | Ý tưởng | Công thức / kiến trúc |
|---|---|---|
| T0 | Tỉ lệ box 2 frame | `τ = Δt / (h_t/h_{t−1} − 1)` |
| T1 | LS5 | hồi quy ln h trên 5 frame |
| T2 | EKF-h | Kalman trên [ln h, 1/TTC], cổng NIS, hysteresis cảnh báo |
| T3 | + cue KLT | điểm góc trong lõi box, theo dõi KLT 2 chiều, tỉ lệ khoảng cách cặp điểm (trung vị + MAD) → đo thứ 2 của EKF |
| T4 | + depth-rate | HybridEKF đo thêm ln Z của D4 — không hơn T2 trên DEV sạch |
| OX-M | Model v10 | Siamese MobileNetV4-S, nối feature 2 crop, hồi quy log τ — **repetition** (tốt trên KITTI, kém trên nuScenes) |
| **OX-S** | Model v13 | so khớp **đa scale**: feature crop frame trước lấy mẫu ở 16 scale × 3×3 dịch, tương quan cosine với crop frame sau, phân loại bin log τ (soft label) + Laplace NLL (ý tưởng Deep Scale, Shi et al. 2023); lấy mẫu bằng 2 MatMul tách trục (trùng `grid_sample`; bản lớn 42,8 → 8,0 ms/cặp trên ONNX Runtime CPU) |

## 2. Kết quả (tóm tắt — mọi số sinh từ JSON bằng script)

Chọn tham số chỉ trên KITTI (+ dev), chấm 1 lần trên **nuScenes val** (v12, 23 scene) và **Argoverse 2 val** (v13, 25 log, camera
dọc 1550×2048, 20 Hz, méo). Box = D1 (YOLOv8s), lớp chính Car/Pedestrian/Cyclist. Bảng đầy đủ + CI: `results/v12/compare.md`,
`results/v13/tables.md`.

**Khoảng cách — AbsRel (box YOLO, GT = mặt gần), thấp hơn tốt hơn**

| Phương pháp | nuScenes | Argoverse 2 | Nhãn (KITTI→nuScenes / →AV2) |
|---|---|---|---|
| D0 tam giác đồng dạng (gốc) | 0.1389 | 0.1271 | — |
| D4 (nền của `math`) | 0.1352 | 0.1193 | không kém / không kém |
| **L1** head dư v11 (`model`) | 0.1210 | **0.1060** | accuracy / accuracy (L1 − D2) |
| L2-int8 | **0.1058** | 0.1097 | accuracy / accuracy (L2 − D4) |

D5 − D4 (Kalman theo track, `math`): nuScenes −0.0027 [−0.0062; +0.0011], AV2 −0.0033 [−0.0079; +0.0012] → không kém, không chắc tốt hơn.

**TTC — MiD ×1e4, thấp hơn tốt hơn**

| Phương pháp | nuScenes | Argoverse 2 | Ghi chú |
|---|---|---|---|
| T0 tỉ lệ box (gốc) | 246.1 | 231.5 | |
| T2 EKF-h | 73.2 | 73.6 | |
| **T3 EKF-h + KLT** (`math`) | **57.4** | **59.3** | T3 − T2: accuracy trên cả 2 tập (AV2 −12.1 [−15.1; −9.6]) |
| **EKF-h + OX-M** (`model`) | 96.2 | 64.3 | repetition trên nuScenes nhưng accuracy trên AV2 → **không ổn định** giữa các tập |
| T-M EKF-h + OX-S | 63.0 (dev) | 70.5 | T-M − T2 trên AV2: **−2.3 [−4.3; −0.8] → accuracy** (luật khoá trước) → nhận làm chế độ `model`; nhưng kém T3 (+10.0 [+8.0; +11.9]) và OX-M (+3.8) trên AV2 |

**Nhận xét:** khoảng cách — model (L1, L2) thắng toán trên cả 2 tập ngoài. TTC — T3 (`math`) tốt nhất trên cả 3 tập (KITTI B1-eval
77.0, nuScenes 57.4, AV2 59.3); model tốt nhất trên AV2 (OX-M 64.3) vẫn kém T3 và lại kém hẳn trên nuScenes (96.2) → với TTC, toán vẫn
hơn model nhẹ. Latency đo trong pipeline (KITTI 0001, 40 frame, range + TTC + hành lang, CPU): `math/math` ~12,5 ms/frame,
`model/model` ~73 ms/frame (L1 ~2,3 ms + OX-M 2 cặp ~5 ms mỗi vật).

So với paper (DistFormer, Zhu & Fang, DisNet, Depth Anything V2, …): `results/v12/best_vs_paper.md` (KITTI: L1 AbsRel All 0.0816 vs
DistFormer 0.1039, box GT).

## 3. Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/dtt/` | `geometry`, `fusion`, `ttc`, `ttc_kf` (EKF), `ttc_multi` (EKF nhiều cue) · `v11/` head L1 · `v12/` bậc thang (`ladder`, `truncation`, `klt_scale`, `l2`, `horizon`, `nusc`, `evalkit`) · `v13/` (`oxs` model, `pairs`, `av2` loader Argoverse 2, `online` bản chạy từng frame cho pipeline) |
| `scripts/` | `100–103` GT/cache nuScenes · `110–122` bậc thang v12 + khoá + bảng · `123–124` bảng so paper · `131–139` v13 (train/export OX-S, tải + GT Argoverse 2, chọn dev, khoá, bảng, bundle, export L1 ensemble) |
| `protocols/` | protocol khoá trước khi mở tập test (`protocol_v12.json`, `protocol_v13.json`), số paper chép tay, danh sách log/scene |
| `results/` | `v12/`, `v13/` bảng + JSON kết quả khoá; `v13_deploy/` bundle cho pipeline (params + ONNX + SHA256) |
| `tests/` | `pytest -q tests` (gồm test online = offline của D5/T3, test hình học OX-S) |

## 4. Chạy

Python `D:\adas_work\.venv` (torch, timm, onnxruntime, opencv, pandas, pyarrow). Đường dẫn dữ liệu trong `config.yaml` (gốc = thư mục
cha của repo, đổi bằng `DTT_ROOT`).

```bash
PY=/d/adas_work/.venv/Scripts/python.exe
$PY -m pytest -q tests
$PY scripts/131_train_oxs.py --seed 17 --arch 32,1,16          # train OX-S (bản chọn)
$PY scripts/132_export_oxs.py --run outputs/<utc>_oxs_32-1-16_s17
$PY scripts/135_v13_eval.py --mode dev --oxs-runs outputs/<...>  # chọn seed + tham số cue trên dev
$PY scripts/135_v13_eval.py --mode locked                       # chấm Argoverse 2 (đã mở 1 lần, không chạy lại)
$PY scripts/138_v13_tables.py --locked outputs/<utc>_v13_locked/results.json --export outputs/<utc>_oxs_export
$PY scripts/139_v13_export_l1_ensemble.py                       # L1 ensemble -> ONNX int8 (model depth)
$PY scripts/136_v13_deploy_bundle.py --l1-export outputs/<utc>_l1ens_export --oxm-export outputs/20261110T123018Z_ttcnet_export
```

Trong pipeline: xem `ADAS_Pipeline_v1/README.md` mục "Chế độ math vs model".

## 5. Giới hạn

- KITTI val / B1-eval đã mở nhiều lần (chỉ mô tả); nuScenes val mở 1 lần ở v12 (dev từ v13); Argoverse 2 mở 1 lần ở v13.
- So paper trên nuScenes không cùng điều kiện (paper train trên nuScenes, module này zero-shot). Không paper nào báo TTC theo vật trên
  nuScenes / Argoverse 2.
- Chưa có ground truth trên camera điện thoại (A73); latency đo trên CPU desktop 1 luồng, chưa đo trên điện thoại.
