# Audit nguồn dữ liệu mở rộng FA26AI71

Ngày kiểm tra: 17-18/09/2026

## 1. Kết luận ngắn

- Quy tắc `60 < V <= 80 km/h -> 55 m` là quy định chính thức tại Điều 11, Bảng 3 của Thông tư 38/2024/TT-BGTVT; không phải chỉ là khuyến nghị báo chí.
- Biển P.121 và ý nghĩa trị số mét được xác nhận trong QCVN 41:2024/BGTVT, Phụ lục B, mục B.21.
- Vạch 1.4 và 2.4 cho phép cắt qua từ phía vạch đứt, cấm lấn/đè từ phía vạch liền. Đây là cơ sở pháp lý cho nhãn `ego_side` và `crossing_allowed`.
- MTSD fully-annotated package có chính xác 25 ảnh và 33 instances của class `regulatory--minimum-safe-distance--g1`: train 23 ảnh/28 instances, val 2 ảnh/5 instances. Không có target instance trong phần annotation test đã tải.
- BDD100K có category white/yellow, single/double và style solid/dashed. Schema chính thức không có nhãn `ego_side`, `crossing_allowed` hay quan hệ rõ ràng cho cặp solid-dashed bất đối xứng; cần re-annotation cho luật Việt Nam.
- CULane chỉ cung cấp lane geometry/scenario benchmark, không cung cấp nhãn màu và kiểu nét. Không dùng CULane để tuyên bố nhận dạng luật làn đường.
- Geo audit tìm được một MTSD candidate tại Ái Tử, Quảng Trị. Biển chỉ khoảng 30 x 31 pixel trong ảnh gốc và trị số không đọc được, nên có thể giữ cho sign-detection training với `distance_value=null`, nhưng không được tính vào tập P.121 có numeric ground truth. Số mẫu đủ toàn bộ nhãn custom hiện vẫn là 0/250 P.121 và 0/500 Lane Legal.

## 2. Legal ground truth đã xác minh

| Claim | Trạng thái | Bằng chứng chính thức | Cách dùng trong hệ thống |
|---|---|---|---|
| P.121 báo cự ly tối thiểu giữa hai xe | CONFIRMED | QCVN 41:2024/BGTVT, Phụ lục B, B.21, PDF trang 86; text extract dòng 3258-3266 | Detect bbox, đọc `distance_value_m`, lưu phạm vi hiệu lực nếu có S.501/P.135 |
| Trị số trên P.121 tính bằng mét | CONFIRMED | QCVN 41:2024/BGTVT, B.21(b) | `distance_value_m` phải là số mét; không hardcode 55 m cho mọi biển |
| 60 < V <= 80 km/h cần tối thiểu 55 m trong điều kiện chuẩn | CONFIRMED | Thông tư 38/2024/TT-BGTVT, Điều 11(2)(a), Bảng 3; text extract dòng 215-238 | Dùng làm rule-based fallback khi không có P.121 và điều kiện áp dụng phù hợp |
| Khi có P.121, khoảng cách không được nhỏ hơn trị số trên biển | CONFIRMED | Thông tư 38/2024/TT-BGTVT, Điều 11(1), dòng 217-221 | Giá trị nhận dạng từ biển ưu tiên cho warning zone trong phạm vi hiệu lực |
| Trời mưa/sương mù/đường trơn/cong/dốc cần khoảng cách lớn hơn | CONFIRMED | Thông tư 38/2024/TT-BGTVT, Điều 11(2)(b), dòng 236-238 | Không tuyên bố 55 m luôn an toàn; thêm `road_condition`/`visibility` vào limitation |
| Vạch 1.4: ngược chiều, được cắt từ phía đứt, cấm từ phía liền | CONFIRMED | QCVN 41:2024/BGTVT, Phụ lục G, dòng 5871-5875 | Nhãn `opposite_direction=true`, `ego_side`, `crossing_allowed` |
| Vạch 2.4: cùng chiều, được cắt từ phía đứt, cấm từ phía liền | CONFIRMED | QCVN 41:2024/BGTVT, Phụ lục G, dòng 6088-6092 | Nhãn `opposite_direction=false`, `ego_side`, `crossing_allowed` |

Lưu ý: rule engine phải phân biệt hai nguồn ngưỡng khoảng cách: giá trị P.121 đang có hiệu lực và Bảng 3 theo tốc độ/điều kiện đường. Không đồng nhất P.121 với biển 55 m.

## 3. Audit nguồn public training

### 3.1 MTSD

- Official landing page xác nhận 100.000 ảnh, gồm 52.000 fully annotated và 48.000 partially annotated, hơn 300 classes và hơn 320.000 labeled signs.
- License được official page công bố là CC BY-NC-SA 4.0, đồng thời yêu cầu tuân thủ Mapillary Terms of Use và đăng nhập để tải. `LICENSE.txt` trong archive ghi CC BY-NC-SA nhưng liên kết nhầm sang BY-NC; dự án áp dụng điều khoản chặt hơn trên official landing page.
- Archive audit xác nhận 41.909 annotation JSON; official split lists có 36.589 train, 5.320 val và 10.544 test IDs.
- Class `regulatory--minimum-safe-distance--g1` xuất hiện trong 25 ảnh/33 instances: train 23/28, val 2/5; 0 bbox lỗi và 0 target image thiếu split.
- Đã lấy được 25/25 candidate images qua Mapillary API và tạo 33 crops. Geo audit có một candidate tại Ái Tử, Quảng Trị và một candidate tại Kampong Cham, Cambodia; candidate Quảng Trị không đọc được trị số do biển quá nhỏ/mờ.

Quyết định: dùng 33 instances cho detection pretraining/rare-class screening. Không dùng MTSD làm numeric-value benchmark và không giảm target 250 ảnh Việt Nam có trị số đọc được.

### 3.2 BDD100K Lane Marking

- Official format có 9 lane categories, 3 directions và 3 styles.
- Các nhãn cần thiết cho pretraining gồm `single/double white/yellow`, `solid/dashed`, `parallel/vertical`.
- Legacy official annotation archive có 100.000 JSON: 70.000 train, 10.000 val, 20.000 test; 95.223 frames có lane labels và tổng cộng 756.016 lane objects.
- Frames có lane theo split: 66.640 train, 9.526 val, 19.057 test. Không dùng test labels để tune hoặc chọn model.
- Official schema không cung cấp `ego_side`, `crossing_allowed`, `same/opposite direction` hay paired-line relation cho một vạch 1.4/2.4.
- Mirror kèm BAIR Open Research Commons license cho educational/research/not-for-profit use. File `LICENSE` của GitHub repository vẫn chỉ là BSD-3-Clause cho toolkit.

Quyết định: dùng cho visual lane-semantic pretraining; custom Vietnam Lane Legal vẫn bắt buộc để đánh giá luật theo phía ego.

### 3.3 CULane

- Local annotation `.lines.txt` chỉ chứa chuỗi tọa độ polyline.
- `train_gt.txt` chứa đường dẫn image/mask và lane-existence flags, không chứa màu hoặc style.
- Chín scenario của evaluator là nhóm điều kiện khó, không phải semantic class của vạch đường.

Quyết định: tiếp tục dùng làm benchmark geometry/F1; không dùng làm nguồn nhãn pháp lý.

### 3.4 Vietnamese traffic-sign candidates trên Kaggle

#### `jaydenguyenx/vietnamese-traffic-signs-detection-and-recognition`

- Đã tải và kiểm trực tiếp archive version 1: 1.170 ảnh PNG, 1.170 YOLO label files, 2.841 objects; split được đóng gói là 900 train, 180 validation và 90 test.
- Taxonomy chỉ có 29 class tổng quát. P.121 không có class riêng; class gần nhất là `other prohibition` với 180 instances trong 152 ảnh trước deduplication.
- Review toàn bộ 138 `other prohibition` instances duy nhất sau exact deduplication không tìm thấy biển P.121 theo mẫu chính thức tại QCVN 41:2024/BGTVT, Hình B.21. Do đó nguồn này đóng góp `0` ảnh P.121 đủ điều kiện.
- Archive có 268 nhóm exact duplicate, gồm 549 file ảnh; 267 nhóm đi qua ranh giới split, tương ứng 547 file. Chỉ còn 889 nội dung ảnh duy nhất. Split gốc bị leakage nghiêm trọng nên không được dùng để báo benchmark.
- 0 bbox sai biên, 0 cặp image/label bị thiếu, nhưng có 6 label file rỗng.
- Kaggle metadata ghi license là `Unknown`; archive không có license/provenance document. Không dùng để train hoặc redistribute cho đến khi chủ dataset cung cấp quyền sử dụng rõ ràng.

Quyết định: loại nguồn này khỏi P.121 acquisition count và khỏi benchmark. Chỉ giữ làm evidence audit/negative candidate; target Vietnam P.121 vẫn là 0/250.

#### `maitam/vietnamese-traffic-signs` (VNTS)

- Archive có 3.216 ảnh JPG, 3.216 YOLO label files và class lists; integrity và SHA-256 đã được kiểm.
- `classes.txt` liệt kê 52 traffic-sign codes nhưng không có `P.121`. Vì P.121 không thuộc taxonomy nên dataset không thể cung cấp ground truth P.121 đúng class.
- Kaggle metadata ghi CC BY-SA 4.0 và mô tả dữ liệu do Data Palpating Team thu thập; tuy vậy nguồn này chỉ phù hợp cho auxiliary traffic-sign pretraining, không giải quyết khoảng trống P.121.

#### `nguyenquyhcmus/vietnamese-traffic-signs`

- Archive có 5.276 sign crops trong 39 thư mục class và ba class-list files. Đây là classification derivative của object-detection data, không có scene context hoặc bbox mới.
- Danh mục 52 code tham chiếu và 39 class thực có đều không chứa `P.121`.
- Kaggle metadata ghi MIT, nhưng vì đây là derivative nên khi dùng vẫn phải giữ provenance và kiểm tra quyền của nguồn gốc.

Quyết định chung: ba Kaggle candidates đã audit đóng góp `0` ảnh P.121. Không tải hàng loạt các archive 1-10 GB khác nếu metadata/class list đã loại trừ P.121; ưu tiên acquisition có mục tiêu và human verification.

## 4. Khoảng trống dữ liệu đã sửa

| Custom set | Mục tiêu | Đã xác minh sẵn sàng | Thiếu hiện tại | Ghi chú |
|---|---:|---:|---:|---|
| Vietnam P.121 real, đủ bbox + trị số | 250 ảnh | 0 | 250 | MTSD có 1 ảnh tại Quảng Trị nhưng trị số không đọc được; giữ `distance_value=null` và không đưa vào val/test numeric |
| Vietnam Lane Legal real | 500 frame | 0 | 500 | BDD100K/CULane không thay thế domain-validation Việt Nam |

Synthetic P.121 train đã được tạo riêng với 1.200 ảnh từ các VNTS road scenes duy nhất và public-domain P.121 template. Bộ này validator pass nhưng không làm giảm khoảng trống 250 ảnh thật và không được dùng cho validation/test. YOLO train-only package có đủ 1.200 image/label pairs và cố ý không tạo synthetic validation split.
| P.121 synthetic | khoảng 1.200 ảnh train-only | 0 | khoảng 1.200 | Chỉ sinh sau khi GVHD duyệt; không đưa vào validation/test |

Các con số trên là collection target của dự án, không phải kết luận rằng Internet hoàn toàn không có ảnh phù hợp. Candidate Kaggle/Roboflow/Mapillary chỉ được tính sau khi audit archive, license, duplicate và nhãn.

### Vietnam Lane Legal candidate preparation

Đã chọn 500 frame thật từ VNTS theo lane-visibility heuristic: 300 train, 100 validation, 100 test; 0 exact duplicate và 0 overlap theo 25 inferred filename groups. Đây mới là candidate set: legal-semantic annotations còn 0/500, và split phải qua near-duplicate/road-segment audit vì nguồn không có GPS/video sequence metadata đầy đủ.

Đã tạo sáu CVAT packages: primary/review cho train, validation và sealed test. Double-label workload là 60 train + toàn bộ 100 validation + 100 test; test packages nằm riêng ngoài public annotation folder.

## 5. Khối lượng annotation đúng

### First pass

- P.121: 250 ảnh.
- Lane Legal: 500 frame.
- Tổng: 750 ảnh/frame.

### Second pass theo protocol đã chốt

- P.121: 20% của 150 train + 100% của 50 val + 100% của 50 test = 130 ảnh.
- Lane Legal: 20% của 300 train + 100% của 100 val + 100% của 100 test = 260 frame.
- Tổng second-pass: 390 ảnh/frame.
- Tổng annotation assignments trước adjudication: 1.140.

Pilot 100 P.121 + 200 lane là một phần của target cuối, không cộng thêm nếu các mẫu đạt QA và được giữ lại.

## 6. Bước thực hiện tiếp theo

1. Trình GVHD bảng quyết định về public pretraining, synthetic train-only và quy mô 250/500.
2. Ba Vietnamese traffic-sign candidates đã được audit từ archive thật và đều có 0 P.121; không tiếp tục tải hàng loạt nguồn không có P.121 trong taxonomy.
3. Acquisition/annotation contract đã được chuẩn bị tại `docs/research/vietnam_p121_acquisition_annotation_plan.md`, gồm quy tắc `distance_value_m=null`, provenance, deduplication và split leakage.
4. Sau khi GVHD duyệt quy mô và nguồn được phép, đưa ảnh vào `E:\Đồ án\data\staging\Vietnam_P121_CUSTOM\incoming`, kiểm provenance rồi mở pilot 100 ảnh.

## 7. Nguồn và provenance

- QCVN 41:2024/BGTVT official PDF: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/51-bgtvt-kem.pdf
- Thông tư 38/2024/TT-BGTVT official metadata: https://vanban.chinhphu.vn/?pageid=27160&docid=211873&classid=1
- Thông tư 38/2024/TT-BGTVT official PDF: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/38-bgtvt.pdf
- MTSD official page: https://www.mapillary.com/dataset/trafficsign
- MTSD paper: https://arxiv.org/abs/1909.04422
- REAP MTSD taxonomy metadata: https://github.com/wagner-group/reap-benchmark/blob/2e702808dc763d65771dc7538d93eff64996a25e/mtsd_label_metadata.csv
- Mapillary legacy-key mapping used for candidate audit: https://github.com/viajerus/mapillary_keys_ids
- Reverse-geocode verification: https://nominatim.openstreetmap.org/
- BDD100K UC Berkeley mirror index: http://dl.yf.io/bdd100k/
- BDD100K official format: https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst
- BDD100K paper: https://arxiv.org/abs/1805.04687
- CULane/SCNN paper: https://arxiv.org/abs/1712.06080
- Vietnamese traffic signs Kaggle page: https://www.kaggle.com/datasets/jaydenguyenx/vietnamese-traffic-signs-detection-and-recognition
- Vietnamese traffic signs Kaggle metadata API (version 1, fetched 18/09/2026): https://www.kaggle.com/api/v1/datasets/view/jaydenguyenx/vietnamese-traffic-signs-detection-and-recognition
- VNTS Kaggle page: https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs
- Vietnamese traffic-sign crops Kaggle page: https://www.kaggle.com/datasets/nguyenquyhcmus/vietnamese-traffic-signs
- Local CULane evidence: `E:\Đồ án\data\canonical\CULane`
- Local dataset validation: `E:\Đồ án\data\copy_validation_report.json`

Downloaded evidence hashes:

- `qcvn41_2024.pdf`: `B6B99D0A0AEB13FE79072831857ECE15BB254D8FB7817E80E4A2739A0D2145CE`
- `thongtu38_2024.pdf`: `B0ADDAF053BD302CF17B9C07EBF5403E29A10F6164AB9112EF0E7C85190C37DC`
- `mtsd_label_metadata.csv`: `427C4DB517CCB06E4E2C1F1784B271149C7E659177562BBE2AA7FF3562624788`
- `mtsd_v2_fully_annotated.zip`: `43F35B002F92BB173C4DD02F8EA20504A56405E3589213FCA5C25C7ED5C9D202`
- `bdd100k_labels.zip`: `7F1F9043C70A6FF0788A323CFB914AECED109A37B7150740D670A347C881394A`
- `vietnamese-traffic-signs-detection-and-recognition.zip`: `EAEFD9B96F6D7B8B29EFF23F6749647A6276096B3542E6D8F39A2F9DF14FBC8F`
- `maitam_vietnamese_traffic_signs.zip`: `052BC980A7206F8DDD1EC2E59098DBD60A42036D3C7F7384ACE4FE6416CBAA76`
- `nguyenquyhcmus_vietnamese_traffic_signs.zip`: `6ED412BC27FF783F4BE89657494C8C8F1C5E023EEF918E4D2636C4A630649466`

## 8. Các claim cũ đã loại bỏ

- Loại bỏ claim 55 m chỉ là khuyến nghị.
- Loại bỏ claim BDD100K dataset mang license CC BY-SA 4.0 khi chưa có dataset terms làm bằng chứng.
- Loại bỏ claim CULane có class màu/style.
- Loại bỏ claim BDD100K biểu diễn đầy đủ vạch solid-dashed bất đối xứng.
- Loại bỏ estimated download size và class count chưa có nguồn.
- Không tính P.121 deficit dựa trên phỏng đoán MTSD; chỉ ghi target Việt Nam thật chưa có là 250.
