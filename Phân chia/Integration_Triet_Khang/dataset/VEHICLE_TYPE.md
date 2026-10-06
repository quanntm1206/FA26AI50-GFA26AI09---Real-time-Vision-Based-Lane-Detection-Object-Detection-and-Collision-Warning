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

## Kiểm trên crop xe BDD100K val (2026-10-06) — KẾT LUẬN: classifier v1 CHƯA dùng được cho camera hành trình
BDD không có nhãn loại thân xe → dùng chỉ số thay thế trên 3,000 crop (2,801 box `car`, 199 `truck`; không bị che/cắt, cao ≥ 48 px):
- **66 % box `car` bị đoán là loại xe tải** (articulated_truck 725, work_van 626, single_unit_truck 495); lưới ảnh cho thấy
  phần lớn là xe con ban đêm/nhòe → model học "ảnh mờ/tối = xe tải" vì các class xe tải chỉ có ảnh camera giám sát MIO-TCD (G1).
- Độ tin cậy top-1 trung vị: 0.99 trên val CompCars/MIO-TCD → 0.72 trên BDD; 20 % crop BDD < 0.5 (val: 2 %);
  theo chiều cao box: 48–80 px 0.67, 80–150 px 0.71, ≥ 150 px 0.85 (G2).
- Overfit theo mẫu xe: train loss 1.00 → 0.12, val loss 0.85 → 1.18, early stop epoch 28 (G3).
- Crop rõ nét ban ngày nhìn từ sau: `sedan` đúng khi kiểm bằng mắt.
Script: `vt_bdd_probe.py` (bản chạy nằm trong scratchpad phiên 2026-10-06).

Hướng sửa (v2): tách file protocol riêng cho classifier để không đổi sha `train_protocol_v1.json` (G6); 2 classifier theo class
detector — xe con (CompCars, gom 3–4 nhóm kích thước) và xe tải (MIO-TCD) (G1, G4); tăng cường dữ liệu kiểu camera hành trình
(tối, nhòe, JPEG, thu nhỏ) và chỉ dùng loại xe khi box ≥ 80 px (G2, G3); tập kiểm thật ~500 crop BDD gán nhãn tay (G5).

## v2 (2026-10-06) — 2 classifier theo class detector, đã sửa lỗi học theo miền ảnh
Protocol `protocol/vehicle_type_protocol_v1.json` (file riêng; `train_protocol_v1.json` đóng băng), pack `car_type_cls_v2`
(CompCars, 4 nhóm kích thước) + `truck_type_cls_v2` (MIO-TCD), 50 % ảnh train làm hỏng kiểu camera hành trình.

| | Val trong miền (mẫu xe chưa thấy) | Silver BDD (AI gán nhãn) v1 → v2 |
|---|---|---|
| Xe con (`yolo11s-cls-car`) | top-1 **0.907**; low 0.943, tall 0.841, minibus_van 0.851, pickup 0.705 | **0.448 → 0.810** (ngày 0.821, đêm 0.683, box 48–80 px 0.773, ≥150 px 0.861) |
| Xe tải (`yolo11s-cls-truck`) | top-1 **0.947**; articulated 0.942, pickup 0.979, single_unit 0.753, work_van 0.915 | 0.366 → 0.484; gộp box truck + đầu kéo thành `heavy_truck` → **0.785** |

Ngưỡng dùng thực tế (`protocol/vehicle_type_inference_v1.json`, luật cố định trong `eval_vehicle_type_silver.py`):
xe con box ≥ 48 px và độ tin cậy ≥ 0.7 → độ chính xác 0.853, giữ 89 % box có nhãn; xe tải ≥ 48 px, ≥ 0.6 → 0.85, giữ 65 %.
Gate máy yếu với v2: `OVERALL READY {'PASS': 5}` (ART, ENV, DET-01, DET-02, VTC-01).
Track mẫu KITTI 0000: 295/651 box xe con có `vehicle_type` (low 128, tall 119, minibus_van 48), còn lại null (box nhỏ / không chắc).

Giới hạn phải ghi trong báo cáo:
- Tập silver do **AI gán nhãn**, chưa có người duyệt; cùng tập đó dùng để chọn ngưỡng và quyết định gộp `heavy_truck`
  → con số silver (đặc biệt xe tải, n = 93) lạc quan. Nên có người duyệt ~50 nhãn để xác nhận.
- Đêm: chính người gán (AI) không xác định được 40/81 crop xe con ban đêm → classifier trả null nhiều ở đêm là đúng mong đợi.
- Pickup xe con chỉ có 1,608 ảnh train (CompCars) → yếu nhất (0.705 trên val).

## Human review of silver labels (addresses "not human-verified")
Run a stratified sample in the browser, then merge agreement stats (does not modify `silver_labels.json`):
```text
python dataset/review_silver_labels.py html --silver <silver_dir> --n 50 --seed 17 --out review.html
# open review.html → correct labels in the dropdowns → Export JSON → human_review.json
python dataset/review_silver_labels.py merge --silver <silver_dir> --review human_review.json --out silver_review_v1.json
```
`silver_review_v1.json` reports overall / per-class agreement and disagreements for the sampled crops.

## Người duyệt nhãn silver (2026-10-07)
Quân duyệt 50 crop lấy mẫu phân tầng (seed 17): khớp với nhãn AI **49/50 = 0.98** (khoảng tin cậy 95 % Wilson từ 0.90); xe con 36/37, xe tải 13/13; lệch duy nhất `car_209` (AI tall → người low). Giới hạn: nhãn AI được chọn sẵn khi duyệt (có thể thiên về đồng ý). Kết quả: `bdd_vehicle_type_silver/review/silver_review_v1.json`.
