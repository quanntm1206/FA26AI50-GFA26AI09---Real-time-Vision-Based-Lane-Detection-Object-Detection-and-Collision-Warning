# v12 — Module tốt nhất của mỗi module vs paper (bảng cho báo cáo)

Sinh bởi `scripts/124_v12_best_vs_paper.py` từ JSON (run khoá 2026-11-14T05:37:44Z, protocol commit `82ab6f4`). Số của mình đọc từ `results/v12/locked_results.json`; số paper chép tay trong `protocols/paper_numbers_v1{1,2}.json`, tên tác giả trong `protocols/paper_authors_v12.json`. **In đậm = tốt nhất cả cột** (AbsRel/SqRel/RMSE/MiD/RTE/ms: thấp hơn tốt hơn; δ1: cao hơn tốt hơn). Ngoặc vuông = CI95 bootstrap cụm (2000 lần, seed 17); paper không báo CI → '–'. Hàng của mình: D0/T0 = phương pháp gốc, cộng các bậc mang nhãn **accuracy** của bậc thang v12 (tốt hơn có ý nghĩa trên KITTI VÀ trên nuScenes). ms/object: CPU desktop 1 luồng.

**Module chọn:** depth = **L2-int8** — tốt nhất ở điều kiện triển khai (box YOLO, GT mặt gần) trên cả KITTI lẫn nuScenes (Bảng J.3) và với box YOLO trên nuScenes theo protocol paper (Bảng J.2, L2 fp32). **L1** tốt nhất khi chấm bằng box GT (J.1, J.2) và trên KITTI theo GT LiDAR p10 kể cả box YOLO (J.1) → thứ hạng L1/L2 phụ thuộc định nghĩa GT và loại box. Riêng Pedestrian trên nuScenes, D0 gốc tốt nhất (J.2b). TTC = **T3** (EKF-h + scale KLT), tốt nhất ở mọi cột sai số (J.4).

## Bảng J.1. Depth trên KITTI 3DOP val — protocol của paper (box GT, GT = LiDAR p10 kiểu DistFormer)

| Phương pháp | AbsRel All ↓ (box GT) | AbsRel Car ↓ | RMSE Car (m) ↓ | δ1 Car ↑ | AbsRel All ↓ (box YOLO) | ms/object ↓ |
|---|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.1277 [0.1219; 0.1352] | 0.1328 [0.1254; 0.1428] | 3.19 | 0.878 | 0.1520 [0.1437; 0.1635] | **0.007** |
| L1 — head dư FUc+R | **0.0816** [0.0795; 0.0837] | **0.0787** [0.0766; 0.0811] | 2.38 | **0.949** | **0.0978** [0.0948; 0.1009] | 0.783 |
| L2 — head bất biến camera (fp32) | 0.1115 [0.1086; 0.1150] | 0.1108 [0.1073; 0.1152] | 2.67 | 0.870 | 0.1154 [0.1125; 0.1187] | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1130 [0.1100; 0.1165] | 0.1116 [0.1082; 0.1160] | 2.74 | 0.871 | 0.1175 [0.1146; 0.1208] | 0.802 |
| SVR — Gökçe et al. (2015) | 1.4720 | – | – | – | – | – |
| IPM — Tuohy et al. (2010) | 0.3900 | – | – | – | – | – |
| DisNet — Haseeb et al. (2018) | 0.2530 | 0.2649 | 6.17 | 0.702 | – | – |
| Zhu & Fang (2019) | 0.5410 | 0.1610 | 3.58 | 0.848 | – | – |
| Depth Anything V2-L — Yang et al. (2024) | 0.2722 | – | – | – | – | – |
| DistFormer — Panariello et al. (2025) | 0.1039 | 0.0997 | **2.11** | 0.943 | – | – |

Mình: 6 lớp có prior, n = 19723 object (box GT), 14160 Car. Paper: số trong DistFormer Table 3/C (DisNet, Zhu & Fang do DistFormer chạy lại; Depth Anything V2 dùng trọng số metric gốc). Hàng 'All' của paper gồm mọi lớp khác DontCare. KITTI val đã mở nhiều lần ở v6–v11 nên cột này là mô tả, không phải test sạch.

## Bảng J.2. Depth trên nuScenes val — protocol của paper (box GT, GT = Z tâm box 3D)

| Phương pháp | AbsRel ↓ (box GT) | RMSE (m) ↓ | δ1 ↑ | AbsRel ↓ (box YOLO) | ms/object ↓ |
|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.1293 [0.1090; 0.1501] | 6.739 | 0.806 | 0.1193 [0.1048; 0.1329] | **0.007** |
| L1 — head dư FUc+R | 0.1079 [0.0951; 0.1239] | 5.842 | 0.871 | 0.1049 [0.0932; 0.1180] | 0.783 |
| L2 — head bất biến camera (fp32) | 0.1293 [0.1137; 0.1448] | 6.256 | 0.800 | **0.1006** [0.0902; 0.1130] | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1265 [0.1120; 0.1420] | 6.121 | 0.804 | 0.1026 [0.0930; 0.1141] | 0.802 |
| SVR — Gökçe et al. (2015) † | 0.5765 | 19.180 | 0.325 | – | – |
| DisNet — Haseeb et al. (2018) † | 0.1847 | 8.270 | 0.766 | – | – |
| Zhu & Fang (2019) † | 0.1495 | 7.507 | 0.845 | – | – |
| DistFormer — Panariello et al. (2025) (no MoM) † | 0.1116 | 6.363 | 0.911 | – | – |
| DistFormer — Panariello et al. (2025) (+MoM) † | **0.0813** | **5.092** | **0.953** | – | – |

† Train trên nuScenes (val chính thức đầy đủ). Mình **zero-shot** (chỉ train KITTI) trên 23 scene val của blob 01, Car/Pedestrian/Cyclist có điểm LiDAR trong box, n = 4345 object (box GT). Dự đoán của mình = mặt gần + ½ chiều dài prior của lớp (prior fit trên KITTI train). → Không cùng điều kiện; in đậm chỉ để đọc nhanh, không phải tuyên bố thắng.

### Bảng J.2b. nuScenes, chỉ Pedestrian, so với mốc zero-shot của paper

| Phương pháp | AbsRel ↓ (box GT) | AbsRel ↓ (box YOLO) |
|---|---|---|
| D0 — tam giác đồng dạng (gốc) | **0.0662** [0.0541; 0.0801] | **0.0794** [0.0691; 0.0933] |
| L1 — head dư FUc+R | 0.0965 [0.0818; 0.1160] | 0.0983 [0.0789; 0.1238] |
| L2 — head bất biến camera (fp32) | 0.1040 [0.0860; 0.1216] | 0.0812 [0.0694; 0.0960] |
| **L2-int8 — module chọn (điện thoại)** | 0.0996 [0.0870; 0.1143] | 0.0867 [0.0747; 0.0999] |
| DistFormer — Panariello et al. (2025) — MOTSynth → nuScenes | 0.1994 | – |

Mình: KITTI → nuScenes, n = 1717 Pedestrian (box GT). Paper: train dữ liệu tổng hợp MOTSynth → nuScenes (DistFormer Table 5). Cùng kiểu zero-shot nhưng tập object khác → chỉ tham khảo.

## Bảng J.3. Depth ở điều kiện triển khai (box YOLOv8s D1, GT = mặt gần) — không có số paper

| Phương pháp | KITTI val AbsRel ↓ | nuScenes val AbsRel ↓ | nuScenes RMSE (m) ↓ | nuScenes δ1 ↑ | ms/object ↓ |
|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.2213 [0.2019; 0.2480] | 0.1389 [0.1151; 0.1651] | 6.017 | 0.838 | **0.007** |
| L1 — head dư FUc+R | 0.1379 [0.1316; 0.1451] | 0.1210 [0.1036; 0.1366] | **5.176** | 0.883 | 0.783 |
| L2 — head bất biến camera (fp32) | **0.0964** [0.0938; 0.0992] | **0.1031** [0.0938; 0.1143] | 5.395 | **0.884** | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1006 [0.0979; 0.1033] | 0.1058 [0.0972; 0.1162] | 5.426 | 0.870 | 0.802 |

Δ nuScenes (bậc − bậc liền trước) và nhãn: L1-D2: -0.0202 [-0.0366; -0.0076] (accuracy); L2-D4: -0.0321 [-0.0460; -0.0174] (accuracy). KITTI val ở đây là mô tả (đã mở nhiều lần).

## Bảng J.4. TTC theo object — bậc gốc + các bậc accuracy (MiD ×1e4)

| Phương pháp | nuScenes MiD ↓ | nuScenes RTE trung vị (%) ↓ | KITTI B1-eval MiD ↓ | KITTI B1-eval RTE trung vị (%) ↓ | Báo động sai/giờ (B1) ↓ | ms/object ↓ |
|---|---|---|---|---|---|---|
| T0 — tỉ lệ box 2 frame (gốc) | 246.1 [208.3; 300.4] | 47.2 | 156.8 [140.7; 174.8] | 36.8 | 253.1 | **0.0004** |
| T1 — LS5 | 96.3 [85.8; 109.2] | 24.8 | 119.4 [101.0; 142.3] | 22.2 | 89.3 | 0.0110 |
| T2 — EKF-h | 73.2 [61.2; 85.0] | 18.7 | 94.7 [83.9; 107.8] | 18.9 | **44.7** | 0.0103 |
| **T3 — EKF-h + scale KLT (module chọn)** | **57.4** [50.2; 64.5] | **14.9** | **77.0** [67.6; 87.7] | **16.0** | **44.7** | 1.9537 |

nuScenes: 23 scene val, track D1 + ByteTrack, GT TTC từ chú thích 3D tại keyframe; KITTI B1-eval: 8 chuỗi Tracking (mô tả). ms/object: bước filter (`scripts/123`, Python 1 luồng); T3 = filter + KLT (1.936 ms, run khoá). Δ nuScenes: T1-T0 -106.0 [-131.5; -84.9]; T2-T1 -17.1 [-23.6; -10.6]; T3-T2 -15.2 [-22.4; -8.4] — cả 3 nhãn accuracy. Không paper nào báo TTC trên nuScenes hay KITTI Tracking → bảng này chỉ so nội bộ.

## Bảng J.5. TTC của paper (tham khảo, KHÔNG cùng tập/metric với Bảng J.4)

| Phương pháp (paper) | MiD ×1e4 ↓ | Tập / mức |
|---|---|---|
| Optical expansion — Yang & Ramanan (2020) | 75.00 | KITTI K-40, pixel |
| TPCV — Ling et al. (2023) | 42.84 | KITTI K-40, pixel |
| ScaleFlow++ — Ling & Sun (2024) | 38.44 | KITTI K-40, pixel |
| Deep Scale — Shi et al. (2023) | 14.40 | TSTTC val, box |

K-40 chấm MiD trên từng pixel (dense optical expansion), còn module của mình chấm trên từng object qua track → khác metric, không in đậm và không xếp hạng chung. TSTTC (Deep Scale) chấm cấp box, gần nhất với cách của mình, nhưng dataset chưa tải nên chưa chạy được.

## Tài liệu tham khảo (hàng paper)

- Gökçe F., Üçoluk G., Şahin E., Kalkan S. Vision-based detection and distance estimation of micro unmanned aerial vehicles. Sensors, 2015.
- Tuohy S., O'Cualain D., Jones E., Glavin M. Distance determination for an automobile environment using inverse perspective mapping in OpenCV. IET Irish Signals and Systems Conference, 2010.
- Haseeb M.A., Guan J., Ristic-Durrant D., Gräser A. DisNet: a novel method for distance estimation from monocular camera. PPNIV workshop @ IROS, 2018.
- Zhu J., Fang Y. Learning object-specific distance from a monocular image. ICCV, 2019.
- Yang L., Kang B., Huang Z., Zhao Z., Xu X., Feng J., Zhao H. Depth Anything V2. arXiv:2406.09414, 2024 (run by DistFormer with the metric-depth weights).
- Panariello A., Mancusi G., Haj Ali F., Porrello A., Calderara S., Cucchiara R. Monocular per-object distance estimation with Masked Object Modeling. CVIU 253, 2025, 104303.
- Yang G., Ramanan D. Upgrading Optical Flow to 3D Scene Flow through Optical Expansion. CVPR, 2020.
- Ling H. et al. Learning Optical Expansion from Scale Matching. CVPR, 2023.
- Ling H., Sun Q. ScaleFlow++. arXiv:2407.09797, 2024 (preprint).
- Shi Y. et al. TSTTC: A Large-Scale Dataset for Time-to-Contact Estimation in Driving Scenarios. arXiv:2309.01539, 2023.

## Nguồn (sha256)

- `results/v12/locked_results.json` `a581d1d88c33`
- `results/v12/ttc_filter_latency.json` `55e584caf922`
- `protocols/paper_numbers_v11.json` `995f09f1e10b`
- `protocols/paper_numbers_v12.json` `f203d41cc565`
- `protocols/paper_authors_v12.json` `e8d4872b9ef2`
