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

## Kết quả train lần 1 (2026-10-06, máy Quân RTX 5060 Ti, chạy song song yolov10s, `workers 2`)
`result_yolo11s-cls_seed17.json`, pack `6dd2e667…19fe`, 17,738 ảnh val (mẫu xe CompCars chưa thấy khi train):
top-1 **0.788**, top-5 0.998, trung bình theo class 0.776.

| Loại | Acc | n val | Nhầm nhiều nhất |
|---|---:|---:|---|
| work_van | 0.963 | 845 | single_unit_truck 20 |
| articulated_truck | 0.928 | 972 | single_unit_truck 60 |
| minibus | 0.899 | 692 | mpv 43 |
| sedan | 0.875 | 5,887 | hatchback 415, sports 195 |
| suv | 0.870 | 3,338 | sedan 198, hatchback 147 |
| single_unit_truck | 0.726 | 543 | articulated_truck 108 |
| pickup | 0.698 | 268 | suv 72 |
| mpv | 0.695 | 843 | suv 76, sedan 75 |
| sports | 0.619 | 2,119 | sedan 640 |
| hatchback | 0.492 | 2,231 | sedan 534, suv 366 |

Đọc kết quả cho bài toán khoảng cách: nhầm lẫn lớn nhất là giữa các loại xe con có kích thước gần nhau
(hatchback/sedan/sports) → sai số chiều cao nhỏ; nhầm SUV ↔ sedan (chênh chiều cao lớn) thấp hơn (suv→sedan 198/3,338).
Fusion nên dùng `confidence` của `vehicle_type` để trộn prior theo loại với prior chung khi classifier không chắc.
Con số trên là trên ảnh CompCars/MIO-TCD, CHƯA kiểm trên crop xe thật từ camera hành trình (BDD) — cần làm trước khi báo cáo.
