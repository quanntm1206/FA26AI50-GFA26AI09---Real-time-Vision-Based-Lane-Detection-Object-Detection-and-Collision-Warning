# Object RV2: so sánh YOLOv10 / YOLO11 / YOLOv8 trên BDD100K, chạy trên 3 máy song song

Mục tiêu:
1. Train và so sánh công bằng 3 họ detector cho báo cáo paper.
2. Có sẵn runner chạy **song song** Lane + Object + Depth.

Chi tiết nghiên cứu và trích dẫn: [`research/RESEARCH_NOTES.md`](research/RESEARCH_NOTES.md).

## 1. Chia máy (nhẹ → nặng theo params chính thức)

| Máy | Thư mục | Họ model | Chạy | Params n / s (M) |
|---|---|---|---|---|
| Máy 1 (nhẹ nhất) | `machine_1_light/` | YOLOv10 | `yolov10n` → `yolov10s` | 2.3 / 7.2 |
| Máy 2 (vừa) | `machine_2_medium/` | YOLO11 | `yolo11n` → `yolo11s` | 2.6 / 9.4 |
| Máy 3 (nặng nhất) | `machine_3_heavy/` | YOLOv8 | `yolov8n` → `yolov8s` | 3.2 / 11.2 |

- Cả 3 máy dùng **cùng** dataset, hyperparameter và seed (`common/protocol.json`, trạng thái `locked`). Không sửa file này trên từng máy.
- Mỗi máy train n trước (kiểm tra nhanh), rồi đến s.

## 2. Dataset: một file duy nhất

| | |
|---|---|
| File | `E:\Đồ án\data\packages\bdd100k_det_yolo_v1.zip` (ZIP không nén, khoảng 4.9 GB) |
| Hash | `E:\Đồ án\data\packages\bdd100k_det_yolo_v1.zip.sha256.json`. **Copy kèm file zip.** |
| Nội dung | BDD100K official train 69.863 ảnh có annotation + val 10.000; nhãn YOLO, 10 class; test không đưa vào |
| Nguồn | `E:\Đồ án\data\canonical\BDD100K` (official split, không resplit) |
| Builder | `E:\Đồ án\data\packages\build_bdd100k_yolo_pack_v1.py` |

SHA-256 thực tế xem trong file `.sha256.json` (cũng chép ở mục 9 khi đóng gói xong). Dataset chỉ dùng nội bộ cho nghiên cứu, **không** đưa lên GitHub/Drive công khai.

## 3. Yêu cầu mỗi máy

- GPU NVIDIA ≥ 8 GB VRAM (s-scale batch 16 ở 640). Thiếu VRAM thì thêm `-Batch 8`: Ultralytics tự tích lũy gradient lên nbs=64, override được ghi vào kết quả.
- Python 3.10–3.12, driver NVIDIA mới. Script tự cài PyTorch CUDA 12.8 (`download.pytorch.org/whl/cu128`) nếu venv chưa có torch CUDA.
- Ổ trống khoảng 15 GB: 5 GB zip + 5 GB giải nén + runs.

## 4. Chạy trên từng máy

1. Copy **toàn bộ** thư mục `Object RV2` cùng `bdd100k_det_yolo_v1.zip` và `bdd100k_det_yolo_v1.zip.sha256.json` sang máy đó (nên đặt trên SSD).
2. Mở PowerShell trong thư mục máy tương ứng và chạy:

```powershell
cd "D:\Object RV2\machine_1_light"      # máy 2: machine_2_medium, máy 3: machine_3_heavy
.\run.ps1 -DatasetZip "D:\data\bdd100k_det_yolo_v1.zip"
```

Linux/WSL:

```bash
cd "Object RV2/machine_1_light" && ./run.sh /data/bdd100k_det_yolo_v1.zip
```

Script tự làm lần lượt:
1. Tạo `.venv`.
2. Cài dependency.
3. Verify SHA-256 rồi giải nén vào `_dataset/`.
4. **Smoke run**: 1 epoch trên 1% data, chỉ để kiểm tra máy. Kết quả bị bỏ qua khi so sánh.
5. Train n, rồi train s. Sau mỗi model sẽ validate trên val và ghi `result_<model>_seed17.json`.

Bị gián đoạn thì **chạy lại đúng lệnh cũ**: script tự resume từ `last.pt` và không ghi đè kết quả đã xong.

## 5. Gửi kết quả về

Mỗi máy gửi lại thư mục `results_machine_X/`, trong đó có:
- `result_*.json`
- `runs/<model>_seed17/weights/best.pt`
- `runs/<model>_seed17/results.csv`
- các plot
- `run_*.log`

## 6. Tổng hợp (làm trên 1 máy chung)

```powershell
# gom 3 thư mục results_machine_* vào results_all\
python common\benchmark_latency.py --results results_all --data <dataset>\bdd100k_det_yolo\data.yaml --out latency.json
python common\compare_results.py --results results_all --latency latency.json --out comparison
```

- Máy chung đề xuất: **RTX 4060 laptop**, vì repo `README.md` quy định runtime cuối báo trên máy này. Chạy cả `benchmark_latency.py` và `parallel_pipeline/parallel_runner.py` ở đó; số đo trên RTX 5060 Ti trong `RESULTS.md` chỉ là phép đo phát triển.
- Latency **chỉ** lấy từ `benchmark_latency.py` chạy trên **một máy chung**: 300 ảnh val, 3 vòng xáo thứ tự, FP16, đo end-to-end.
- Speed in ra lúc train trên từng máy **không** dùng để so sánh.
- Kết quả gồm: `comparison.md/csv`, `per_class_mAP.csv`, `fig_map_vs_params.png`, `fig_map_vs_latency.png`.
- Model nào chưa có kết quả được liệt kê là `Missing`, không tự điền số.

## 7. Chạy song song Lane + Object + Depth

```bash
python parallel_pipeline/parallel_runner.py --mode both --source <video|folder ảnh> --frames 300 \
  --lane-onnx <ufld-r18.onnx> --yolo <best.pt> --out parallel_report.json
python parallel_pipeline/parallel_runner.py --mode both --dummy --frames 60 --out dummy.json   # kiểm tra không cần GPU
```

- So sánh chế độ tuần tự với chế độ song song (mỗi model một thread, ghép kết quả theo `frame_id`, gắn cờ stale nếu quá 300 ms, model lỗi thì fail-closed).
- Kết quả đo thật trên RTX 5060 Ti: `parallel_pipeline/RESULTS.md`.
- UFLD ONNX gốc của nhóm: `E:\FA26AI71_Quan\artifacts\lane\export\validation_review1\ufld_bestval_20260928_r4\ufld-r18.onnx`.

## 8. Kiểm thử package

```bash
python -m pytest -q tests      # CPU-only, không cần GPU/dataset
```

Tests kiểm:
- thứ tự máy nhẹ → nặng;
- protocol không dùng test split;
- verify hash, giải nén, phát hiện thiếu nhãn;
- tổng hợp báo `Missing` và bỏ qua smoke run;
- runner song song xử lý đủ frame, nhanh hơn tuần tự, fail-closed, gắn cờ stale.

## 9. Provenance và kiểm chứng

- Dataset zip: 4,711,973,344 bytes, SHA-256 `49948bc88abe3a81fb7337bd14dc63cd07978035c0f91fcc931843f6f2dc84cc`.
  - `testzip` CRC sạch.
  - Đủ 69,863 / 10,000 cặp ảnh + nhãn (`E:\Đồ án\data\packages\verify_pack_v1.log`).
- Đã chạy thử end-to-end trên dữ liệu thật (RTX 5060 Ti, WSL, Ultralytics 8.4.171, torch 2.11+cu128): `verification/smoke_train_*.log`, `verification/result_*_smoke.json`.
  - setup: sha ok, giải nén, đếm file khớp;
  - smoke train yolov10n và yolo11n: exit 0;
  - chạy lại lần hai: no-op.
  - mAP của smoke run **không phải** kết quả.
- **Params/GFLOPs trong bảng paper là số fused** (`deepcopy(model).fuse()`), khớp bảng chính thức Ultralytics.
  - Lý do: số "as loaded" của YOLOv10 còn tính head one-to-many chỉ dùng lúc train.
  - Cả hai số đều có trong `result_*.json`.
- Danh sách file và SHA-256 của package: `PACKAGE_MANIFEST.json`.
- Thư mục benchmark bị đánh dấu `INVALID` / `SUPERSEDED` được giữ lại làm bằng chứng lỗi đã sửa (xem file `.txt` trong từng thư mục). Chỉ dùng `bench_rtx5060ti_v4*`.

## 10. License

- Code Ultralytics: AGPL-3.0.
- BDD100K: dùng cho nghiên cứu, không phát hành lại công khai.
- Depth Anything V2: xem model card trên Hugging Face.

Đây là thí nghiệm nghiên cứu, **không phải** hệ thống an toàn cho xe thật.
