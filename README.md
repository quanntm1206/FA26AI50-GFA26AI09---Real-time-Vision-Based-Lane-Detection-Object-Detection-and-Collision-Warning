# ADAS_Pipeline_v1 — pipeline tích hợp FA26AI71 (Task 2)

Một chương trình, một khung hình: **làn (CLRNet + C16 + sự kiện làn) ∥ vật (D1 + ByteTrack) → khoảng cách V2 → TTC
scale-change → hành lang ego → cảnh báo Safe / Warning / Critical**. Không train gì mới: tái dùng model và code đã
chốt trong 3 báo cáo con Task 2 (Lane, Object, Khoảng cách/TTC). Kết quả và thảo luận: Chương 6 của báo cáo tổng.

| Khối | Lấy từ | Ghi chú |
|---|---|---|
| CLRNet-R18 ONNX fp32 (SHA `a6f17c53…`) | `07_KHANG_PIPELINE_HANDOFF/models/lane_onnx/` | cắt theo tỉ lệ CULane như app |
| C16 marking ONNX, 7 JSON tham số, camera profile A73 | Drive `ADAS/Pipeline-material` (Quân) | kiểm `SHA256SUMS.txt` |
| Code làn: `run_clrnet`, `MarkingRef`, `ego_geometry_indices`, `LaneEventEngine` | repo nhóm `feature/adas-prototype-v1` @ `f4332e7` | import trực tiếp, không chép |
| D1 = YOLOv8s ft 960 + RFS (SHA `f5d7772f…`) | `Pipeline-material/models/object/yolov8s_best.pt` | 7 lớp; luật đổi nhãn VN = `vn_class_remap.py` |
| Khoảng cách V2 + TTC + mức cảnh báo | `Distance_TTC_v2/src/dtt` (`dtt.ttc`) | TTC online khớp hàm offline (test) |

## Cài đặt

1. Python 3.11 + `torch`, `ultralytics 8.4.171`, `onnxruntime-gpu`, `opencv-python`, `pandas`, `pyyaml`, `pytest`
   (máy nhóm: `D:\adas_work\.venv`).
2. Tải Drive `Pipeline-material` vào **đường ngắn** (Windows MAX_PATH): mặc định `<ổ đĩa>/adas/Pipeline-material`;
   kiểm SHA: `tr -d '\r' < SHA256SUMS.txt | sha256sum -c -`.
3. Lấy code làn của Quân ở commit f4332e7: `git -C <clone nhóm> worktree add --detach <ổ đĩa>/adas/qrepo f4332e7`.
4. Đường dẫn khác mặc định → đặt biến môi trường (xem `config.yaml`): `DOAN_ROOT`, `ADAS_MATERIAL`, `QUAN_REPO`,
   `DTT_REPO`, `KITTI_TRACKING`, `CLRNET_ONNX`, `ADAS_OUT`.

ONNX Runtime ≥ 1.21 bản GPU cần `ort.preload_dlls()` thì CUDA EP mới chạy (đã gọi trong `adas.lane.ort_providers`).

## Chạy

```bash
PY=/d/adas_work/.venv/Scripts/python.exe
$PY -m pytest -q tests                                     # 6 test, không cần model
$PY scripts/01_run.py --kitti-seq 0000 --max-frames 100    # smoke: frames.jsonl + overlay.mp4 + run.json
$PY scripts/01_run.py --video LaneTeach_20261004_113904.mp4 \
    --camera <material>/camera_profiles/a73/20261004_113904.json --vn-remap   # video A73 (10 fps, 1280x720)
$PY scripts/02_eval_kitti.py                               # E1: 18 chuỗi KITTI Tracking (protocols/protocol_e1.json)
$PY scripts/03_latency_pc.py                               # E3: latency từng stage, tuần tự vs song song
$PY scripts/04_latency_a73.py                              # E3: latency ORT CPU trên Galaxy A73 qua adb
$PY scripts/05_variants_kitti.py --e1 outputs/<..._e1>   # E1b: P0 / P1 xe dẫn đầu / P2 cắt ngang (khám phá)
$PY scripts/01_run.py --kitti-seq 0007 --fcw-policy lead_only --cutin   # chạy pipeline với biến thể
```

`04_latency_a73.py` cần APK `android_bench` (ORT Android 1.20.0):
`cd android_bench && JAVA_HOME=<Android Studio>/jbr ./gradlew assembleRelease`.

## Cấu hình chính (`config.yaml`)

- `corridor.mode`: `fixed` (mặc định, `|X̂| ≤ 1.75 m`) hoặc `lane_then_fixed` (biên làn ego, không có làn thì cố định).
  Mặc định đổi sang `fixed` **sau** E1 (post-hoc, xem báo cáo §6.4); E1 luôn chạy `lane_then_fixed` để chấm cả hai.
- `ttc`: 10 fps, cửa sổ 5, Warning ≤ 2.7 s, Critical ≤ 1.5 s (giống phần Khoảng cách/TTC).
- `fcw.policy`: `all_in_path` (mặc định) hoặc `lead_only` (chỉ xe dẫn đầu); `cutin.enabled` (mặc định tắt). Xem E1b, báo cáo §6.8.
- `detector.vn_remap`: bật bằng `--vn-remap` khi chạy video Việt Nam.

## Đầu ra

Mỗi lần chạy ghi `outputs/<UTC>_<tên>/` với `_meta` (argv, SHA config, SHA weight, GPU, provider). Không ghi đè.

## Giới hạn đã biết

Prototype nghiên cứu, **không phải hệ thống an toàn**. Prior chiều cao H_eff là của camera KITTI; trên A73 khoảng cách
tuyệt đối chưa kiểm được (TTC không phụ thuộc H). Model làn ngoài miền trên KITTI (làn ego tìm được 54% khung).
Lane ∥ object trong 2 thread gần như không nhanh hơn tuần tự (tranh GPU + GIL).
