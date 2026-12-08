# v13 — Argoverse 2 (tập ngoài thứ 3) + model TTC OX-S

Run khoá 2026-11-20T18:30:03Z (head `c35fda8`), protocol `protocols/protocol_v13.json`. Bootstrap cụm = log (2000 lần, seed 17). Số đọc từ JSON; script này không tính gì từ dữ liệu.

## Bảng 1. TTC theo object, MiD ×1e4 (thấp hơn tốt hơn), track D1 + ByteTrack, lớp chính

| Phương pháp | Argoverse 2 (v13, mở 1 lần) | nuScenes val (v12) | KITTI B1-eval (v12, mô tả) | AV2 RTE trung vị % | AV2 coverage |
|---|---|---|---|---|---|
| T0 tỉ lệ box 2 frame | 231.5 [210.1; 260.9] | 246.1 [208.3; 300.4] | 156.8 [140.7; 174.8] | 60.5 | 0.984 |
| T1 LS5 | 153.2 [129.0; 184.9] | 96.3 [85.8; 109.2] | 119.4 [101.0; 142.3] | 36.3 | 0.944 |
| T2 EKF-h | 73.6 [64.3; 84.9] | 73.2 [61.2; 85.0] | 94.7 [83.9; 107.8] | 19.1 | 0.939 |
| T3 EKF-h + KLT (math) | **59.3 [52.0; 68.2]** | **57.4 [50.2; 64.5]** | **77.0 [67.6; 87.7]** | 15.9 | 0.938 |
| T4 Hybrid + depth | 74.0 [64.1; 86.4] | 74.5 [61.2; 87.4] | 94.3 [83.3; 106.9] | 19.0 | 0.939 |
| OX-M (model v10) | 64.3 [57.1; 72.5] | 96.2 [86.6; 105.2] | 89.6 [79.0; 101.2] | 17.3 | 0.932 |
| T-M EKF-h + OX-S (model v13) | 70.5 [62.4; 79.9] | – | – | 18.4 | 0.938 |

T-M trên nuScenes = số dev khi chọn tham số (nuScenes val đã mở ở v12, dùng làm dev ở v13) → không phải test sạch. T-M không có số KITTI B1-eval (không chạy ở v13).

## Bảng 2. So sánh cặp trên Argoverse 2 (Δ = mới − cũ, CI95)

| So sánh | Δ AV2 | Nhãn AV2 | Nhãn v12 (KITTI→nuScenes) |
|---|---|---|---|
| T-M-T2 | -2.3 [-4.3; -0.8] | accuracy | – |
| T-M-T3 | +10.0 [+8.0; +11.9] | mô tả | – |
| T-M-OX-M | +3.8 [+1.3; +6.2] | mô tả | – |
| T1-T0 | -63.8 [-76.2; -49.1] | accuracy | accuracy |
| T2-T1 | -42.5 [-47.6; -37.2] | accuracy | accuracy |
| T3-T2 | -12.1 [-15.1; -9.6] | accuracy | accuracy |
| T4-T2 | +0.3 [-0.3; +1.0] | non-inferior | non-inferior |
| OX-M-T2 | -5.7 [-9.2; -2.2] | accuracy | repetition |
| D1-D0 | -0.0022 [-0.0063; +0.0022] | non-inferior | no KITTI gain |
| D2-D1 | -0.0059 [-0.0123; -0.0003] | accuracy | non-inferior |
| D3-D2 | +0.0004 [-0.0004; +0.0013] | non-inferior | no KITTI gain |
| D4-D2 | +0.0003 [-0.0012; +0.0018] | non-inferior | non-inferior |
| L1-D2 | -0.0130 [-0.0182; -0.0077] | accuracy | accuracy |
| L2-D4 | -0.0102 [-0.0162; -0.0042] | accuracy | accuracy |
| L2-L1 | +0.0031 [-0.0045; +0.0095] | mô tả | no KITTI gain |

Luật nhận T-M (khoá trước): T-M is ADOPTED as the pipeline 'model' TTC iff the AV2 cluster-bootstrap CI95 of MiD(T-M) - MiD(T2) (primary classes, D1 boxes) has upper bound < 0 ('accuracy'); upper bound < +5 MiD = 'non-inferior' (kept but not recommended over T3); otherwise negative result. No change after opening.

## Bảng 3. Depth, AbsRel (lớp chính)

| Bậc | AV2 box YOLO, mặt gần | AV2 box GT, mặt gần | AV2 box YOLO, tâm box | nuScenes v12, box YOLO, mặt gần |
|---|---|---|---|---|
| D0 tam giác đồng dạng | 0.1271 [0.1172; 0.1370] | 0.1315 [0.1210; 0.1427] | 0.1229 [0.1124; 0.1333] | 0.1389 [0.1151; 0.1651] |
| D1 prior mặt gần | 0.1249 [0.1128; 0.1378] | 0.1244 [0.1153; 0.1341] | 0.1195 [0.1075; 0.1325] | 0.1428 [0.1198; 0.1683] |
| D2 + cue tiếp đất | 0.1190 [0.1091; 0.1295] | 0.1204 [0.1111; 0.1303] | 0.1151 [0.1048; 0.1260] | 0.1412 [0.1154; 0.1694] |
| D3 horizon từ lane | 0.1195 [0.1091; 0.1300] | 0.1205 [0.1110; 0.1302] | 0.1154 [0.1048; 0.1263] | 0.1415 [0.1176; 0.1690] |
| D4 box cắt mép | 0.1193 [0.1090; 0.1300] | 0.1214 [0.1117; 0.1316] | 0.1156 [0.1052; 0.1268] | 0.1352 [0.1162; 0.1509] |
| L1 head dư v11 | **0.1060 [0.0957; 0.1161]** | **0.1184 [0.1086; 0.1284]** | **0.1001 [0.0899; 0.1102]** | 0.1210 [0.1036; 0.1366] |
| L2 head bất biến camera | 0.1091 [0.0978; 0.1201] | 0.1270 [0.1138; 0.1404] | 0.1081 [0.0963; 0.1196] | **0.1031 [0.0938; 0.1143]** |
| L2-int8 (model, phone) | 0.1097 [0.0989; 0.1204] | 0.1247 [0.1119; 0.1374] | 0.1083 [0.0968; 0.1195] | 0.1058 [0.0972; 0.1162] |

D5 (Kalman theo track) trên box track khớp GT, n = 24925: D4 0.1181 → D5 0.1149, Δ -0.0033 [-0.0079; +0.0012].

Quần thể AV2: 67098 object (62188 lớp chính) trong 25 log; khớp box YOLO 28954.

## Bảng 4. OX-S (model TTC v13)

| Mục | Giá trị |
|---|---|
| Backbone | mobilenetv4_conv_small.e2400_r224_in1k (stride 8), 16 bin log τ ∈ [-0.4, 0.2], crop 64/96 px |
| Kích thước ONNX | fp32 0.30 MB, int8 0.19 MB |
| Latency CPU 1 luồng / cặp | fp32 1.31 ms, int8 1.27 ms (median) |
| KITTI holdout MiD cặp | torch 196.2, int8 196.5, tỉ lệ box 331.7 |
| Tham số cue (chọn trên dev) | sigma_scale 0.5, sigma_floor 0.02, seed run `outputs/20261120T173015Z_oxs_32-1-16_s41` |
