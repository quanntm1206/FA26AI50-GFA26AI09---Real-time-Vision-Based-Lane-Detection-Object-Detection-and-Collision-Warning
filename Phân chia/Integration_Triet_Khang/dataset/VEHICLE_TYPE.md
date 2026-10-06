# Phân loại loại thân xe (VTC-01) — để chọn kích thước xe khi tính khoảng cách

Luồng: detector (`car` / `truck` / `bus`) → cắt từng xe → `yolo11s-cls` → `vehicle_type` (trường tuỳ chọn trong `track_frame_v1`)
→ fusion của Khang lấy `size_prior_v1.vehicle_types[<loại>]` (dài/rộng/cao + sigma, có trích nguồn) thay cho `classes.car/truck`.
`vehicle_type` = null hoặc loại không có trong prior → dùng prior theo class như cũ.

| Mục | Giá trị |
|---|---|
| Model | `yolo11s-cls.pt` (Ultralytics chính thức), imgsz 224, 30 epoch, patience 10, batch 64, SGD lr0 0.01, seed 17 — block `vehicle_type` của `protocol/train_protocol_v1.json` |
| Máy train | máy YẾU (`object/machine-1-light-yolov10s`), sau yolov10s |
| Pack | `vehicle_type_cls_v1.zip` (registry `vehicle_type_cls_v1`), builder `dataset/build_vehicle_type_cls_v1.py` |
| Nguồn | **CompCars** web-nature (loại xe chính thức của từng mẫu xe: MPV, SUV, hatchback, sedan, minibus, fastback, estate, pickup, sports, crossover, convertible, hardtop convertible — tên lấy từ `misc/car_type.mat`), cắt theo bbox chính thức; **MIO-TCD** chỉ cho `work_van`, `single_unit_truck`, `articulated_truck` (KHÔNG lấy `pickup_truck` của MIO-TCD: class pickup sẽ thành ~96 % ảnh camera giám sát góc cao → model học theo miền ảnh thay vì hình dáng xe) |
| Chia val | CompCars theo **mẫu xe** (15 % model_id, hash cố định) → val đo khả năng nhận loại trên mẫu xe chưa thấy; MIO-TCD theo id ảnh % 10 |
| Kết quả | `vehicle_type/result_yolo11s-cls_seed17.json`: top-1/top-5, độ chính xác từng class, số ảnh val từng class, confusion matrix (dòng = loại thật) — predict trên TOÀN BỘ ảnh val |

Giới hạn phải ghi trong báo cáo: ảnh CompCars là ảnh web (nhiều góc, xe rõ, chủ yếu xe Trung Quốc 2005–2015), MIO-TCD là camera
giám sát góc cao — khác camera hành trình; cần kiểm thêm trên crop xe từ BDD trước khi tin con số. License: CompCars chỉ nghiên
cứu phi thương mại, không phát tán lại; MIO-TCD CC BY-NC-SA 4.0.

## Tải dữ liệu (đã làm 2026-10-06)
CompCars theo `instruction.txt` chính thức: `data.zip` + `data.z01`–`data.z22` (tổng ~16.5 GB), mật khẩu giải nén nằm trong
instruction.txt. File công khai trên Google Drive hay báo "Quota exceeded" → đã copy server-side sang Drive `ADAS/data/staging/CompCars`
(trừ `data.z02`, đang tải lại tự động). Giải nén bằng 7-Zip trực tiếp từ bộ chia phần, rồi:
```powershell
cd "Phân chia\Integration_Triet_Khang\dataset"
python build_vehicle_type_cls_v1.py --compcars "E:\Đồ án\data\staging\CompCars\data" --miotcd-tar <MIO-TCD-Localization.tar> --out "E:\Đồ án\data\packages\vehicle_type_cls_v1.zip"
```

## Kết quả build và giới hạn đã biết
- CompCars: thiếu `data.z02` (Drive tác giả báo Quota exceeded, Dropbox đã gỡ file) → 7878 file không giải nén được; builder ghi `compcars_missing_image` trong PACK_MANIFEST. Ảnh thiếu tập trung theo vài hãng/mẫu xe (không ngẫu nhiên).
- 3 loại xe tải/van chỉ có ảnh MIO-TCD (camera giám sát) → dùng classifier theo class detector: detection `car` chỉ chọn trong các loại xe con (sedan, suv, hatchback, mpv, minibus, sports, pickup), detection `truck` chỉ chọn trong pickup/work_van/single_unit_truck/articulated_truck.
- Gộp loại theo kích thước: fastback, estate → sedan; crossover → suv; convertible, hardtop convertible → sports.
