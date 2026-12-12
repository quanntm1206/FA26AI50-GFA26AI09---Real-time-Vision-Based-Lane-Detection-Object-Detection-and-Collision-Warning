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
| KITTI (Object, Depth; Tracking là benchmark trên website, không có trong paper 2012) | Andreas Geiger, Philip Lenz, Raquel Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012 | https://www.cvlibs.net/datasets/kitti/ | đánh giá ByteTrack (TRK-01), depth/size prior (Khang) | CC BY-NC-SA 3.0 |
| COCO (RLE mask: nguồn là cocoapi, paper không mô tả định dạng này) | Tsung-Yi Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. arXiv:1405.0312 | https://arxiv.org/abs/1405.0312 · cocoapi `common/maskApi.c` | giải mã mask nuImages | — |

## 3. Model / thuật toán
| Model | Trích dẫn | Link | Dùng cho |
|---|---|---|---|
| YOLOv10 | Ao Wang et al. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024. arXiv:2405.14458 | https://arxiv.org/abs/2405.14458 | detect, máy yếu (yolov10s) |
| YOLOv8 / YOLO11 (+ `-seg`, `-cls`) | Ultralytics (Glenn Jocher et al.), phần mềm, `ultralytics==8.4.171` | https://docs.ultralytics.com/models/yolov8/ · https://docs.ultralytics.com/models/yolo11/ · https://github.com/ultralytics/ultralytics | detect/seg máy vừa + mạnh; classifier loại xe `yolo11s-cls` |
| ByteTrack | Yifu Zhang et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022. arXiv:2110.06864 | https://arxiv.org/abs/2110.06864 | tracking protocol v1 (TRK-01 legacy); baseline so sánh của v2 |
| **BoT-SORT** (ĐANG DÙNG) | Nir Aharon, Roy Orfaig, Ben-Zion Bobrovsky. *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* arXiv:2206.14651, 2022 (MOT17: MOTA 80.5, IDF1 80.2, HOTA 65.0) | https://arxiv.org/abs/2206.14651 | tracker của `protocol/tracking_protocol_v2.json` (bù chuyển động camera GMC); KITTI held-out IDF1 0.717 |
| Depth Anything V2 | Lihe Yang et al. *Depth Anything V2.* NeurIPS 2024. arXiv:2406.09414 | https://arxiv.org/abs/2406.09414 | depth metric (Khang) |
| TrackEval `kitti_2d_box` (ĐANG DÙNG luật lọc) | Jonathon Luiten, Arne Hoffhues. *TrackEval* (code đi kèm HOTA) | https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/kitti_2d_box.py | luật lọc `metrics_kitti_filtered` (max_occlusion 2, max_truncation 0, min_height 25) trong `track_tools.py` evaluator v2 |

## 3b. Paper tham khảo cho kế hoạch gap Object (kế hoạch gap Object — file local, không lên git) — CHƯA dùng trong kết quả, đã kiểm tên/nguồn 2026-10-08
| Paper | Trích dẫn | Link | Gap / phase | Dùng thế nào |
|---|---|---|---|---|
| OC-SORT | Jinkun Cao, Jiangmiao Pang, Xinshuo Weng et al. *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking.* CVPR 2023. arXiv:2203.14360 | https://arxiv.org/abs/2203.14360 | O-G1 pedestrian tracking / P2 | dùng quan sát thật để sửa lỗi Kalman tích luỹ khi bị che → ứng viên tracker cho người đi bộ, xe máy |
| Deep OC-SORT | Gerard Maggiolino, Adnan Ahmad, Jinkun Cao et al. *Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification.* arXiv:2302.11813, 2023 | https://arxiv.org/abs/2302.11813 | O-G1 / P2 | OC-SORT + appearance thích nghi → ứng viên khi ID switch pedestrian cao |
| HOTA | Jonathon Luiten, Aljosa Osep, Patrick Dendorfer et al. *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking.* International Journal of Computer Vision (2020). arXiv:2009.07736 | https://arxiv.org/abs/2009.07736 | O-G4 đánh giá / P1 | thay evaluator tự viết bằng TrackEval chính thức, báo HOTA/DetA/AssA |
| LVIS (repeat factor sampling) | Agrim Gupta, Piotr Dollár, Ross Girshick. *LVIS: A Dataset for Large Vocabulary Instance Segmentation.* arXiv:1908.03195, 2019 | https://arxiv.org/abs/1908.03195 | O-G1 class hiếm / P3 | repeat factor sampling (Appendix B.2 của paper; paper chọn t = 0.001, dự án dùng t = 0.2 trên BDD): lặp ảnh chứa class hiếm (motorcycle, bicycle, rider) khi fine-tune |
| SAHI | Fatih Cagatay Akyon, Sinan Onur Altinuc, Alptekin Temizel. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* arXiv:2202.06934, 2022 | https://arxiv.org/abs/2202.06934 | O-G2 object nhỏ/xa / P3 | slicing khi suy luận (+6.8 AP FCOS) và khi fine-tune (+12.7 AP); chỉ thử offline vì tốn latency |
| MobileSAM | Chaoning Zhang, Dongshen Han, Yu Qiao et al. *Faster Segment Anything: Towards Lightweight SAM for Mobile Applications.* arXiv:2306.14289, 2023 | https://arxiv.org/abs/2306.14289 | O-G3 mask phủ thấp / P4 | mask theo prompt = box của detector (~10 ms/ảnh theo paper) → so với seg model trên tỉ lệ có mask + latency |
| Temperature scaling | Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. arXiv:1706.04599 | https://arxiv.org/abs/1706.04599 | O-G6 confidence cho fusion / P5 | hiệu chỉnh 1 tham số trên val |
| Multivariate detection calibration | Fabian Küppers, Jan Kronenberger, Amirhossein Shantia et al. *Multivariate Confidence Calibration for Object Detection.* CVPR 2020 Workshops (SAIAD). arXiv:2004.13546 | https://arxiv.org/abs/2004.13546 | O-G6 / P5 | calibration theo cả vị trí/kích thước box (box nhỏ, ở rìa ảnh) |
| ACDC | Christos Sakaridis, Haoran Wang, Ke Li et al. *ACDC: The Adverse Conditions Dataset with Correspondences for Robust Semantic Driving Scene Perception.* ICCV 2021 (bản mở rộng T-PAMI). arXiv:2104.13395 | https://arxiv.org/abs/2104.13395 | O-G5 thời tiết xấu / P5 | tập kiểm ngoài miền: 4,006 ảnh sương mù / đêm / mưa / tuyết (chỉ đánh giá) |

## 3c. Paper ĐÃ DÙNG cho ego corridor (2026-10-09)
| Tên | Trích dẫn | Link | Dùng ở đâu | Dùng thế nào |
|---|---|---|---|---|
| Putting Objects in Perspective | Derek Hoiem, Alexei A. Efros, Martial Hebert. CVPR 2006, pp. 2137–2144, doi:10.1109/CVPR.2006.232 (bản mở rộng IJCV 80(1):3–15, 2008) | https://mlanthology.org/cvpr/2006/hoiem2006cvpr-putting | `runtime/horizon.py` (ego corridor, ground-contact range) | ý tưởng: chiều cao ảnh của vật + chiều cao thật tiền định → ước lượng góc nhìn/đường chân trời. Bản đơn giản: offset pitch theo frame từ box `car` (cao 1.5 m), median 10 frame. KITTI held-out: ước lượng xa hơn thật > 20 %: 28.8 % → 5.2 % |

## 3e. Paper đã đọc full-text 2026-11-01 (ngưỡng box nhỏ, quantization, dữ liệu)
| Tên | Trích dẫn | Link | Dùng ở đâu | Dùng thế nào |
|---|---|---|---|---|
| KITTI object difficulty | Trang đánh giá KITTI Object 2D | https://www.cvlibs.net/datasets/kitti/eval_object.php | `small_box_preregistration.md`, `d5_preregistration.md` | nguồn của mức Moderate 25 px; paper 2012 chỉ nêu 40 px |
| Pedestrian evaluation | P. Dollár, C. Wojek, B. Schiele, P. Perona. *Pedestrian Detection: An Evaluation of the State of the Art.* IEEE TPAMI 2012 | https://doi.org/10.1109/TPAMI.2011.155 | nghiên cứu box nhỏ | định nghĩa near ≥ 80 px, medium 30–80 px, far ≤ 30 px, reasonable ≥ 50 px |
| Expansion segmentation | J. Byrne, C. J. Taylor. *Expansion Segmentation for Visual Collision Detection and Estimation.* ICRA 2009 | https://doi.org/10.1109/ROBOT.2009.5152487 | nghiên cứu box nhỏ | sai số TTC tương đối tỉ lệ với nhiễu pixel chia kích thước ảnh của vật |
| COCO area ranges | cocoapi `cocoeval.py` | https://github.com/cocodataset/cocoapi | nghiên cứu box nhỏ | small < 32², medium 32²–96², large > 96²; không có trong paper COCO |
| Copy-Paste | G. Ghiasi et al. *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation.* CVPR 2021 | https://doi.org/10.1109/CVPR46437.2021.00294 | kế hoạch gap VRU | chưa dùng trong kết quả |
| IDD | G. Varma et al. *IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unconstrained Environments.* WACV 2019 | https://doi.org/10.1109/WACV.2019.00190 | kế hoạch gap VRU | chưa dùng trong kết quả |
| Integer quantization | B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018 | https://doi.org/10.1109/CVPR.2018.00286 | int8 trên điện thoại | không nói gì về fp16, nên không áp dụng cho E5 |
| Quantization whitepaper | R. Krishnamoorthi. *Quantizing deep convolutional networks for efficient inference: A whitepaper.* arXiv:1806.08342, 2018 | https://arxiv.org/abs/1806.08342 | int8 trên điện thoại | không thử entropy hay percentile calibration |

## 3f. Paper ĐÃ DÙNG cho horizon / lane ảo (app_fps_protocol_v1 amendment 6, 2026-11-20)
| Tên | Trích dẫn | Link | Dùng ở đâu | Dùng thế nào |
|---|---|---|---|---|
| VPGNet | S. Lee et al. *VPGNet: Vanishing Point Guided Network for Lane and Road Marking Detection and Recognition.* ICCV 2017 | https://doi.org/10.1109/ICCV.2017.215 | `marking/VanishingPoint.kt`, `marking/LanePlausibility.kt` | lane hội tụ về điểm tụ → loại lane không hội tụ (kết quả: FAIL gate G3/OV, cờ tắt) |
| Flat-road geometry | G. P. Stein, O. Mano, A. Shashua. *Vision-based ACC with a Single Camera: Bounds on Range and Range Rate Accuracy.* IEEE IV 2003 | https://doi.org/10.1109/IVS.2003.1212895 | `marking/VirtualLane.kt`, `CalibrationActivity.kt` | lane ảo từ hàng horizon + chiều cao camera + bề rộng xe |
Kiểm Crossref provenance `pass` (2026-11-20).
## 4. Ghi chú phương pháp tự làm (không phải paper, phải mô tả trong báo cáo)
- Pack seg BDD100K v1: mask **dẫn xuất** = vùng liên thông 8 hướng của semantic map chính thức (`dataset/BDD100K_INSSEG.md`).
- Pack det BDD100K v2: sửa lỗi v1 thiếu pedestrian/motorcycle/bicycle (tên 2018 `person/motor/bike`), `protocol/dataset_registry_v1.json`.
- A73 camera yaw tự hiệu chỉnh: hướng trung vị của tâm làn CLRNet trên mặt đường (xe chạy song song làn trung bình) → `camera_yaw_deg = -atan(median heading)`; pitch tĩnh tốt hơn pitch trọng lực theo frame (bề rộng làn IQR 0.20 vs 0.49–0.53 m).
- Instance bị che tách mảnh → nối 1 polygon bằng cầu nối bề rộng 0 (IoU polygon–mask trên nuImages val: 0.695 → 0.995).

## 3d. Paper / tài liệu ĐÃ DÙNG cho TTC và cảnh báo va chạm (2026-10-16)
| Tên | Trích dẫn | Link | Dùng ở đâu | Dùng thế nào |
|---|---|---|---|---|
| Scale-change TTC | G. P. Stein, O. Mano, A. Shashua. *Vision-based ACC with a Single Camera: Bounds on Range and Range Rate Accuracy.* IEEE Intelligent Vehicles Symposium 2003 | — | `runtime/fcw_scale.py`, artifacts `t3_ttc_fcw_carla_20261016/ttc_v2.py` | TTC ≈ 1 / (tốc độ thay đổi ln chiều cao box) thay vì đạo hàm khoảng cách |
| Theil–Sen | P. K. Sen. *Estimates of the Regression Coefficient Based on Kendall's Tau.* JASA 1968 | — | `ttc_v2.py` (E2) | độ dốc trung vị của ln(h) theo thời gian, cửa sổ 1 s |
| Kalman filter | R. E. Kalman. *A New Approach to Linear Filtering and Prediction Problems.* J. Basic Engineering 1960 | — | `runtime/fcw_scale.py` (E4) | Kalman vận tốc hằng trên ln(h), q 0.5, r 0.02 |
| Euro NCAP AEB C2C | Euro NCAP, *Test Protocol — AEB Car-to-Car systems* (CCRs / CCRm / CCRb) | https://www.euroncap.com | `scripts/risk/carla_fcw_capture.py` | chỉ là cảm hứng kịch bản trên CARLA, không phải bài thử chuẩn |
| Clopper–Pearson | C. J. Clopper, E. S. Pearson. *The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial.* Biometrika 1934 | — | báo cáo 4.9 | CI95 chính xác cho tỉ lệ 34/51 |
| ISO 15623 | ISO 15623:2013 *Intelligent transport systems — Forward vehicle collision warning systems — Performance requirements and test procedures* | https://dig.watch/wp-content/uploads/ISO_15623_2013_EN.pdf | `docs/reports/app/warn_rules_v19.md` (amendment 19) | định nghĩa TTC (vận tốc tương đối hằng) và yêu cầu không gây cảnh báo phiền / cảnh báo sai |
| CAMP FCW | Kiefer et al. (CAMP), *Forward Collision Warning Requirements Project Final Report*, NHTSA DOT HS 809 574 | https://rosap.ntl.bts.gov/view/dot/34015 | amendment 19 | ngưỡng cảnh báo theo inverse TTC (giống biến r = 1/TTC của EKF-h) |
| Euro NCAP AEB/LSS VRU v4.4 | Euro NCAP, *AEB/LSS VRU Systems Test Protocol v4.4* | https://cdn.euroncap.com/cars/assets/euro_ncap_aeb_lss_vru_test_protocol_v44_dd724da89d.pdf | amendment 19 | mốc FCW trước TTC 1.7 s, so với ngưỡng 2.7 s của app |
| TTC từ chuyển động | M. Kılıçarslan, J. Y. Zheng. *Predict Vehicle Collision by TTC From Motion Using a Single Video Camera.* IEEE T-ITS 2019, doi 10.1109/TITS.2018.2819827 (Crossref provenance pass 2026-11-22) | https://doi.org/10.1109/tits.2018.2819827 | amendment 19 | TTC đơn camera từ độ giãn ảnh cần lọc nhiễu; cơ sở cho ứng viên U1 (cận dưới inverse TTC) |

## 3g. Paper ĐÃ DÙNG cho ổn định lane / box / lead trên app A73 (app_fps_protocol_v1 amendment 4-5, 2026-11-19)
| Tên | Trích dẫn | Link | Dùng ở đâu | Dùng thế nào |
|---|---|---|---|---|
| UFLDv2 row anchor | Z. Qin, P. Zhang, X. Li. *Ultra Fast Deep Lane Detection With Hybrid Anchor Driven Ordinal Classification.* IEEE TPAMI | https://doi.org/10.1109/TPAMI.2022.3182097 | `marking/LaneCurve.kt`, `UfldV2Decoder.kt` (window), RT1 grid 200 | lý do lượng tử hoá theo hàng; đường cong thay cho điểm (L1), cửa sổ softmax (SD), lưới mịn (RT1) — đều không qua gate |
| Lane tracking Kalman | J. C. McCall, M. M. Trivedi. *Video-Based Lane Estimation and Tracking for Driver Assistance.* IEEE T-ITS 7(1), 2006 | https://doi.org/10.1109/tits.2006.869595 | `marking/LaneSmootherV3.kt` (L2) | Kalman trên hệ số đường cong theo slot — kết quả âm (J2 tệ hơn) |
| 1 Euro filter | G. Casiez, N. Roussel, D. Vogel. *1 € Filter.* ACM CHI 2012 | https://doi.org/10.1145/2207676.2208639 | `proto/BoxSmoother.kt` (B1, mặc định), `marking/LaneHudSmoother.kt` (HS, âm) | lọc box hiển thị theo tốc độ |
| SORT | A. Bewley et al. *Simple Online and Realtime Tracking.* IEEE ICIP 2016 | https://doi.org/10.1109/ICIP.2016.7533003 | `proto/BoxSmoother.kt` | giữ box 3 frame khi mất track |
Kiểm Crossref provenance `pass` (2026-11-19). Chỉ dùng ý tưởng phương pháp, không dùng số liệu benchmark của paper.
