# Lane cong — lane_curve_protocol_v1 (CLRNet-R18, CULane)

Trạng thái: **hoàn tất phần VAL + điện thoại** (2026-11-13). Mức bằng chứng: **Moderate** (gate đã đăng ký đều PASS, 3/3 seed nhất quán, nhưng CI 95 % của curve chồng với base, n = 3).
Test CULane chạy 1 lần: đã pre-register (`lane_test_once_protocol_v1.json`, script `scripts/lane/test_once_lane.sh`), **chưa chạy** theo quyết định của người dùng (2026-11-12).
Protocol: `lane_curve_protocol_v1.json`, đăng ký 2026-11-04 trước mọi số F1 trên tập con cong; amendment 1–2 thêm trước khi train.
Kết quả: `D:\FA26AI71_lane_curve\results\clrnet_{laneiou,rfs}_seed{17,29,43}.json`; chấm bằng evaluator CULane chính thức (IoU 0,5, width 30).
Tập test không được dùng để chọn model.

## Thiết lập
- **C0 — tập con cong.** Điểm ảnh = độ lệch vuông góc lớn nhất của các điểm GT so với dây cung (chỉ lấy y ≥ 270). Ngưỡng = phân vị 0,90 của
  điểm trên train = **5,92 px**. Kết quả: val_curve 816 / 9 675 ảnh; val_straight là phần còn lại.
- **C1 LaneIoU** (Honda & Uchida, CLRerNet, WACV 2024): thay LineIoU trong loss và trong cost gán động; mọi thứ khác giữ nguyên.
- **C2 RFS**: lặp lại ảnh cong theo repeat factor sampling của LVIS (Gupta, Dollár, Girshick, CVPR 2019), r = max(1, √(t/f)).
  Ở đây t = 0,40 và f = 0,10, nên r = 2 cho 10 % ảnh train cong nhất (amendment 1; công thức gốc đăng ký với t = f cho r = 1, tức không lặp ảnh nào).
- Seed 17 / 29 / 43, 15 epoch, checkpoint cuối (`14.pth`), giống base (amendment 2).

## Kết quả VAL (F1, mean ± std, 95 % CI t df 2)
| Variant | full | curve | straight |
|---|---|---|---|
| base | 0.7989 ± 0.0043 [0.788, 0.810] | 0.6540 ± 0.0120 [0.624, 0.684] | — |
| C1 LaneIoU | 0.7953 ± 0.0049 | 0.6486 ± 0.0142 | 0.8066 |
| **C2 RFS** | **0.8026 ± 0.0046** | **0.6815 ± 0.0016 [0.678, 0.686]** | 0.8120 |

Theo seed: RFS full 0.7995 / 0.8078 / 0.8004, curve 0.6831 / 0.6817 / 0.6798. LaneIoU full 0.7992 / 0.7898 / 0.7969, curve 0.6559 / 0.6576 / 0.6322.

## Gate
| Gate | C1 LaneIoU | C2 RFS |
|---|---|---|
| V1 curve ≥ base + 1,0 điểm (≥ 0.6640) | FAIL (−0,55) | **PASS (+2,75)** |
| V2 full ≥ base − 0,2 điểm | FAIL (−0,36) | **PASS (+0,37)** |
| claim_rule: CI curve nằm hoàn toàn trên CI base | — | **không chứng minh được**: cận dưới RFS 0.678 < cận trên base 0.684, vì std của base lớn (0.012) |
| Deploy G2: app-path VAL ≥ 0.795368 | — | **PASS: 0.81064** (seed 29) |
| Deploy G1: parity điện thoại ≥ 0,95 (300 ảnh VAL, A73) | — | **PASS: 0.9933** (`docs/reports/app/group_d_v1.json`, nhánh `app/exp-test-20261110`, commit `9e9e362`) |

**Cách viết kết luận**
- RFS qua cả hai gate đã đăng ký, nên được chọn để deploy.
- Không viết "RFS cải thiện có ý nghĩa thống kê": với n = 3, CI vẫn chồng nhau. Viết: "curve +2,75 điểm (mean), 3/3 seed đều cao hơn mean của base, phương sai rất thấp".
- Full +0,37 nằm trong mức dao động giữa các seed, nên viết "không giảm full".
- LaneIoU là kết quả âm, ghi lại như vậy.

## Model deploy (app-path, ONNX 800×320)
- Chọn checkpoint có VAL full cao nhất trong 3 seed RFS: seed 29, `14.pth` sha `f13c87b8…`.
- Export bằng `scripts/lane/curve_export_rfs.sh` → `export_quan_lane_onnx.py`, `status: success`.

| VAL F1, app-path | full | curve | straight |
|---|---|---|---|
| CLRNet base `a6f17c53` (đang dùng) | 0.8054 | 0.6420 | 0.8178 |
| RFS seed 29 | 0.8106 | 0.6829 | 0.8206 |

- Số của model deploy chỉ nói về file được dùng trên điện thoại. Kết luận về phương pháp lấy theo mean 3 seed ở bảng trên.
- Model giữ nguyên kiến trúc và output contract, nên app và `ClrnetDecoder` không phải đổi.

## Trên điện thoại (A73, group D 2026-11-11)
- G1 0.9933 PASS, variant `clrnet800_rfs` (sha `0885f6e3…`). Infer p50 424,1 ms với ORT thread mặc định (`E:\adastest_data\runs\groupD\lane\culane_lat_clrnet800_rfs\results.json`).
  Chưa đo với `xnnpack4`; cùng graph với `clrnet800` (282,2 ms với xnnpack4, `phone_lane_gs_v3.md`), nên kỳ vọng tương đương nhưng chưa đo.
- Lane mặc định chỉ đổi trên nhánh prototype `proto/depth-lane-rfs-20261110`. Bản release vẫn dùng `clrnet800`; đổi default cần người dùng duyệt.

## Kết luận (Moderate)
1. RFS tăng curve **+2,75 điểm** (mean 3 seed), 3/3 seed đều cao hơn mean của base (std 0,0016). Full không giảm (+0,37, trong mức dao động seed).
2. Theo luật claim đăng ký trước, **chưa chứng minh** được là cải thiện có ý nghĩa thống kê: CI curve [0,678; 0,686] chồng với base [0,624; 0,684], vì std của base lớn.
3. LaneIoU (C1) là kết quả âm: curve −0,55, full −0,36.
4. Model deploy (seed 29) trên app-path: curve 0,6829 so với 0,6420 của base; parity điện thoại đạt.

## Còn lại
1. Test CULane một lần (chờ người dùng): RFS 3 seed qua `finalize_quan_lane_culane.py`; base dùng lại kết quả Task 2 (test 0,7914 ± 0,0023, curve 0,6827; tái lập bằng `test_once_summary.py`).
2. Đổi model lane mặc định của release sang RFS: cần người dùng duyệt.

## Tài liệu tham khảo
- Gupta, Dollár, Girshick. *LVIS: A Dataset for Large Vocabulary Instance Segmentation.* CVPR 2019, pp. 5356–5364 (repeat factor sampling, mục 4).
  https://openaccess.thecvf.com/content_CVPR_2019/html/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.html
- Honda, Uchida. *CLRerNet: Improving Confidence of Lane Detection with LaneIoU.* WACV 2024, pp. 1176–1185 (arXiv 2305.08366).
  https://openaccess.thecvf.com/content/WACV2024/html/Honda_CLRerNet_Improving_Confidence_of_Lane_Detection_With_LaneIoU_WACV_2024_paper.html
