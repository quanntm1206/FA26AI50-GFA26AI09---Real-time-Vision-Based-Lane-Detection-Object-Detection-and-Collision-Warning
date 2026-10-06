# REFERENCES — paper / dataset / model dùng cho phần Object + tích hợp

Mã arXiv và tiêu đề đã kiểm trực tiếp trên export.arxiv.org ngày 2026-10-06; MIO-TCD kiểm qua trang IEEE/PubMed.
Khi trích trong báo cáo: dùng đúng mục "Trích dẫn" bên dưới, ghi license của dataset.

## 1. CompCars — classifier loại thân xe (VTC-01)  ★ tham khảo chính cho phần loại xe
- **Trích dẫn:** Linjie Yang, Ping Luo, Chen Change Loy, Xiaoou Tang. *A Large-Scale Car Dataset for Fine-Grained Categorization and Verification.* CVPR 2015. arXiv:1506.08959.
- Paper: https://arxiv.org/abs/1506.08959 · PDF: https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/CompCars.pdf · Trang dataset: https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/
- Nội dung chính: 214,345 ảnh, 1,716 mẫu xe, 163 hãng; 2 nguồn: web-nature (nhiều góc nhìn) và surveillance-nature (50,000 ảnh mặt trước).
  Mỗi mẫu xe có 5 thuộc tính: tốc độ tối đa, dung tích, số cửa, số ghế, **loại xe (12 loại)**: MPV, SUV, hatchback, sedan, minibus,
  fastback, estate, pickup, sports, crossover, convertible, hardtop convertible (tên chính xác lấy từ `misc/car_type.mat`).
  Nhãn ảnh web: hướng nhìn (-1 không rõ, 1 trước, 2 sau, 3 ngang, 4 trước-ngang, 5 sau-ngang) + 1 bbox `x1 y1 x2 y2` (1-based).
  Có sẵn split cho phân loại fine-grained (make/model), xác minh xe (verification) và dự đoán thuộc tính.
- Dùng trong dự án: cắt xe theo bbox → nhãn loại thân xe → `vehicle_type_cls_v1` → `yolo11s-cls`; chia val theo **mẫu xe** (khác split của paper, ghi rõ trong báo cáo).
- Tải: `instruction.txt` chính thức → Dropbox / Google Drive, `data.zip` + `data.z01–z22` (web-nature, ~16.5 GB), `sv_data.*` (surveillance); mật khẩu giải nén ghi trong instruction.txt.
- License: chỉ nghiên cứu phi thương mại, không sao chép/phát tán lại.
- Bản sao trên Drive dự án: `ADAS/data/staging/CompCars/`.

## 2. Dataset khác
| Dataset | Trích dẫn | Link | Dùng cho | License |
|---|---|---|---|---|
| BDD100K | Fisher Yu et al. *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020. arXiv:1805.04687 | https://arxiv.org/abs/1805.04687 · http://bdd-data.berkeley.edu | detect 10 class (pack v2), seg dẫn xuất từ semantic map, lane | nghiên cứu, không phát tán công khai |
| nuScenes / nuImages | Holger Caesar et al. *nuScenes: A multimodal dataset for autonomous driving.* CVPR 2020. arXiv:1903.11027 | https://arxiv.org/abs/1903.11027 · https://www.nuscenes.org/nuimages | pack seg mask chính thức (thí nghiệm v2) | điều khoản nuScenes, phi thương mại |
| Cityscapes | Marius Cordts et al. *The Cityscapes Dataset for Semantic Urban Scene Understanding.* CVPR 2016. arXiv:1604.01685 | https://arxiv.org/abs/1604.01685 · https://www.cityscapes-dataset.com | builder seg instance (chưa tải: cần đăng nhập) | phi thương mại |
| MIO-TCD | Zhiming Luo et al. *MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization.* IEEE TIP 27(10), 2018. doi:10.1109/TIP.2018.2848705 | https://ieeexplore.ieee.org/document/8387876 · https://tcd.miovision.com | loại xe tải/van (work_van, single_unit_truck, articulated_truck, pickup) | CC BY-NC-SA 4.0 |
| KITTI (Tracking/Object/Depth) | Andreas Geiger, Philip Lenz, Raquel Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012 | https://www.cvlibs.net/datasets/kitti/ | đánh giá ByteTrack (TRK-01), depth/size prior (Khang) | CC BY-NC-SA 3.0 |
| COCO (định dạng RLE mask) | Tsung-Yi Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. arXiv:1405.0312 | https://arxiv.org/abs/1405.0312 · cocoapi `common/maskApi.c` | giải mã mask nuImages | — |

## 3. Model / thuật toán
| Model | Trích dẫn | Link | Dùng cho |
|---|---|---|---|
| YOLOv10 | Ao Wang et al. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024. arXiv:2405.14458 | https://arxiv.org/abs/2405.14458 | detect, máy yếu (yolov10s) |
| YOLOv8 / YOLO11 (+ `-seg`, `-cls`) | Ultralytics (Glenn Jocher et al.), phần mềm, `ultralytics==8.4.171` | https://docs.ultralytics.com/models/yolov8/ · https://docs.ultralytics.com/models/yolo11/ · https://github.com/ultralytics/ultralytics | detect/seg máy vừa + mạnh; classifier loại xe `yolo11s-cls` |
| ByteTrack | Yifu Zhang et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022. arXiv:2110.06864 | https://arxiv.org/abs/2110.06864 | tracking (TRK-01) |
| Depth Anything V2 | Lihe Yang et al. *Depth Anything V2.* NeurIPS 2024. arXiv:2406.09414 | https://arxiv.org/abs/2406.09414 | depth metric (Khang) |

## 4. Ghi chú phương pháp tự làm (không phải paper, phải mô tả trong báo cáo)
- Pack seg BDD100K v1: mask **dẫn xuất** = vùng liên thông 8 hướng của semantic map chính thức (`dataset/BDD100K_INSSEG.md`).
- Pack det BDD100K v2: sửa lỗi v1 thiếu pedestrian/motorcycle/bicycle (tên 2018 `person/motor/bike`), `protocol/dataset_registry_v1.json`.
- Instance bị che tách mảnh → nối 1 polygon bằng cầu nối bề rộng 0 (IoU polygon–mask trên nuImages val: 0.695 → 0.995).
