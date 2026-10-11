# Depth baseline 2 — Metric3D v2 (ViT-Small)

Ngày 2026-10-12 · nhánh `quan/metric3d-baseline` (tách từ `khang/prototype-pipeline-v1` @ d2a0437 + runtime fix 5fb6780).
Mục đích: hoàn thành checklist Task 2 mục 2.1 — Baseline 2 của component Depth (Depth Anything V2 Metric Small là Baseline 1).

## Thiết lập
| Hạng mục | Giá trị |
|---|---|
| Model | Metric3D v2 `metric3d_vit_small` (torch.hub `yvanyin/metric3d`), 37.5 M tham số |
| Weights | `metric_depth_vit_small_800k.pth`, 150,120,967 bytes, sha256 `b34b2a2be9148054991cef7e417930e1320602ba7bc503b0ee4e7888543728f6` (`results/metric3d/dense_metric3d_meta.json`) |
| Tiền xử lý | đúng demo chính thức `hubconf.py`: resize giữ tỉ lệ vào 616×1064, pad bằng mean, scale intrinsics; depth metric = canonical × fx_scaled / 1000, clip 0–300 m (`src/geodepth/perception/metric3d.py`) |
| Intrinsics | fx, fy, cx, cy từ calib P2 của từng ảnh KITTI |
| Cue khoảng cách | median depth trong 50 % lõi box GT (`dense_box_median`, giống hệt baseline DAv2), map lưu 644×364 (nearest) |
| Dữ liệu | KITTI Object, split theo ngày của Khang (seed 17); bảng object dựng lại trùng khớp `results/objects/objects_summary.json` (40,570 object; val 692, test 2,776 xe) |
| Môi trường | torch 2.11.0+cu128 (venv handoff, không đổi) + thư mục riêng `mmengine 0.10.7`, `timm 1.0.15`, shim `mmcv.utils` (Metric3D chỉ import Config/collect_env/get_git_hash từ mmcv, không dùng op mmcv) |
| Phần cứng | RTX 5060 Ti; 834 ảnh val+test trong 229 s (~0.27 s/ảnh gồm đọc ảnh, PROVISIONAL) |

## Kết quả (`results/eval/eval_p_day_dense_{val,test}/tables.md`)
| Method | val AbsRel | val MAE (m) | test AbsRel | test MAE (m) | test δ1 |
|---|---|---|---|---|---|
| G1 prior hình học theo lớp | 0.0722 | 2.34 | 0.1017 | 3.11 | 0.876 |
| **Metric3D v2 ViT-S, median box** | **0.1447** | **4.66** | **0.1277** | **3.94** | **0.785** |
| Depth Anything V2 Metric-S, median box (tái lập) | 0.2521 | 7.34 | 0.2941 | 7.92 | 0.342 |

- DAv2 chạy lại cho test 0.2941 so với 0.2942 trong báo cáo của Khang → chuỗi dữ liệu/đánh giá tái lập đúng.
- Metric3D-S tốt hơn DAv2-S khoảng 2.3× (test AbsRel 0.128 so với 0.294) nhờ dùng intrinsics thật của camera (Metric3D chuẩn hoá về
  "canonical camera" rồi quy đổi bằng fx), trong khi DAv2 metric học scale trên Virtual KITTI và không biết intrinsics.
- Cả hai dense baseline vẫn kém prior hình học G1 (0.1017) và phương pháp B-shape của Khang (0.0709): median trong box lẫn nền/che khuất,
  sai số tăng mạnh ở xe xa. Kết luận của Khang (dùng cue hình học + hiệu chỉnh học máy) không đổi.
- Paper Metric3D v2 báo KITTI AbsRel 0.044 (ViT-L) cho depth dày đặc so với LiDAR; không so trực tiếp với sai số khoảng cách tới vật
  (GT = góc gần nhất đáy box 3D) ở đây.

## Test split
Test chỉ dùng để báo cáo baseline, không chọn model. Lần mở test đầu tiên của config `p_day_dense` bị lỗi khi nạp `type_probs`
trước khi tính bất kỳ số nào; lần chạy lại dùng `--confirm-reopen` và được ghi trong `results/metric3d/TEST_OPENED_p_day_dense.json`.

## Tái lập
```bash
export KITTI_OBJECT_ROOT=<KITTI Object>  # chỉ cần label_2, calib + ảnh val/test + 1 ảnh mỗi nhóm calib
python scripts/prepare_kitti.py --image-size-mode calib_group
python scripts/cache_dense_depth.py --method dav2 --splits val test
PYTHONPATH=$PYTHONPATH:<thư mục chứa mmengine, timm, shim mmcv> python scripts/cache_dense_depth.py --method metric3d --splits val test
python scripts/evaluate.py --eval-config configs/eval/p_day_dense.yaml --split val
python scripts/evaluate.py --eval-config configs/eval/p_day_dense.yaml --split test
```
