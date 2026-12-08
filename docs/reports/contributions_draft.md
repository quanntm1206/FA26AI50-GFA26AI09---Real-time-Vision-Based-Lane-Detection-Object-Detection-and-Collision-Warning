# Đóng góp từng thành viên — DRAFT (chờ nhóm duyệt, chưa đưa vào báo cáo)

Nguồn: git history toàn bộ nhánh (`git shortlog -sne --all`, `git log --all --author=…`), các workspace `Phân chia/`, `Phân chia/README.md` (bảng phân vai ngày 2026-09-21), `Phân chia/Integration_Triet_Khang/KHANG_DEPTH_INTEGRATION.md`, Table 2.1 của báo cáo v10. Số liệu đo ngày 2026-12-08.

## Bằng chứng git (mọi nhánh, không chỉ `main`)

| Identity git | Commit | Khoảng thời gian | Nhánh chính |
|---|---|---|---|
| Nguyen Tran Minh Quan (2 email) | 1.298 | 2026-09-21 → 2026-12-07 | `main`, `final_RP`, `object/*`, `lane/*`, `app/*`, `carla/*` |
| dokang307 (Do Khang) | 158 | 2026-10-22 → 2026-11-21 | `depth/dev-math-model-20261121` (84), `ttc/dev-oxs-v13-20261121` (84), `pipeline/exp-depth-ttc-v10` (47), `pipeline/dev-math-vs-model-20261121` (37), `pipeline/dev-depth-ttc` (36), `pipeline/feat-range-merge` (32), `pipeline/exp-adas-v1-range-v4/v6/v7` (25/28/31), `pipeline/dev-adas-v1` (20) |
| Khang (Do Khang) | 87 | 2026-10-08 → 2026-11-12 | `pipeline/feat-task3-product` (25), các nhánh `pipeline/*` ở trên (14 mỗi nhánh) |
| Claude (công cụ AI) | 20 | — | — |
| Nguyen Minh Triet | **0** | — | không có identity git nào |

Commit của Khang **không nằm trong lịch sử `main`**: các nhánh depth/TTC chỉ được port lại vào app qua commit của Quân, ví dụ "amendment 14 step 5: Kotlin port of Khang D5 depth …". Đây là lý do `main` hiển thị 892/892 commit của một người.

## Bảng đề xuất (thay Table 2.1 + đoạn văn ở II.1.1, và dùng cho `CONTRIBUTORS.md`)

| Thành viên | Vai | Phần việc có bằng chứng trong repo | Bằng chứng |
|---|---|---|---|
| Nguyen Tran Minh Quan (SE194342) | Trưởng nhóm | Lane detection (baselines, UFLDv2 student chưng cất từ CLRNet), tích hợp app Android, protocol và amendments, gán nhãn và đánh giá, so sánh open-source, CARLA, báo cáo | `main`/`final_RP`; `Phân chia/Quân/`; `apps/android/`; `scripts/ext75/` |
| Do Khang (SE196305) | Thành viên | Distance/TTC: các bản range v4–v7, v10, v11, v13 (OX-S), mô hình toán so với mô hình học; chạy trên phone (`android_adas`, `scripts/07_phone_run.py`); train detector fold B trên máy m2 (`results/d4_20261022_m2_friend_foldB`); geodepth; gói sản phẩm (gateway inference, load test) | 245 commit trên các nhánh `depth/*`, `ttc/*`, `pipeline/*`; `Phân chia/Khang/`; được port vào app ở amendment 14 |
| Nguyen Minh Triet (SE194257) | Thành viên | Object detection và tracking (theo phân vai 2026-09-21: YOLOv10n/s/m + ByteTrack, gói Kaggle `01_TRIET_KAGGLE`) | `Phân chia/Triết/` (78 file, do Quân commit ngày 2026-09-21); `Phân chia/README.md`. **Không có commit mang tên Triết** → cần bằng chứng khác: log train Kaggle, kết quả trên Drive, tin nhắn giao/nhận việc |

## Cần nhóm xác nhận trước khi đưa vào báo cáo

1. Phần việc thật của Triết, kèm bằng chứng nằm ngoài git (Drive `ADAS/results/…`, notebook Kaggle). Nếu không có bằng chứng, báo cáo phải ghi rõ, không được suy diễn.
2. Kết quả trong báo cáo có dùng phần nào của Khang: range v13/OX-S? detector fold B?
3. Việc ghi "Claude (AI tool) — 20 commit" và việc dùng AI trong nghiên cứu: template FPT có yêu cầu khai báo không?
4. Đoạn văn đề xuất cho II.1.1 (sẽ thay câu "its experimental branch (final_RP) has 878 commits…"):
   > The work of each member is in git on different branches: the depth and TTC branches of Do Khang (245 commits on `depth/*`, `ttc/*` and `pipeline/*`) were ported into the app by the team leader (for example amendment 14), so the history of `main` shows one author. Table 2.1 lists the evidence for each member.


---

## Cập nhật 2026-12-08 (sau khi nhóm trả lời)

### Triết — câu đề xuất (thay dòng Triết trong Table 2.1 và thêm vào II.1.1)

Vai trong Table 2.1: "Object detection and tracking (separate pipeline, not used in the results)".

> Nguyen Minh Triet built a separate object detection and tracking pipeline (YOLOv10 n/s/m with ByteTrack, trained on Kaggle). It was not integrated into the app, and its results were produced with a different data split and set-up, so this report neither uses them nor compares them with the shipped detector.

Bằng chứng: `Phân chia/Triết/` (78 file, commit bởi Quân ngày 2026-09-21), `Phân chia/README.md`. Không có commit mang tên Triết. Câu trên không nói pipeline tốt hay kém, chỉ nói vì sao nó không có trong báo cáo.

### Khang — báo cáo v11 đang ghi gì (đã đối chiếu với git)

| Chỗ trong v11 | Nội dung | Đối chiếu git |
|---|---|---|
| Table 2.1 | "Distance and TTC; integrated PC pipeline" | Khớp: `ADAS_Pipeline_v1` (commit 07740948, Khang, 2026-10-28), range v4 (79225938, dokang307) |
| Appendix A, amendment 14 | "Integrate v13 depth and TTC (T3, D5, L1)" | Khớp: 29c37684 đăng ký amendment 14; 13b2aeb3 port Kotlin "Khang D5 depth"; ab057a68 kết luận **D5 NOT PASS**, app giữ v2m / ekf_h |
| Table C.3.3, D5 row | D5 (research) FAIL, two gates on the phone | Khớp với ab057a68 |
| OX-S, OX-M, L1, T-M | các research rung | từ nhánh `ttc/dev-oxs-v13-20261121` của Khang |
| **Danh mục nguồn ngoài** | "GitHub branches ttc/dev-oxs-v13-20261121 and depth/dev-math-model-20261121, commit 856e08c8, author Khang ... **both branches have been merged into the main branch**" | **SAI**: 856e08c8 không nằm trong `origin/main` (`git merge-base --is-ancestor` trả 1). Cùng dòng ghi "public repository" trong khi README ghi repo **private** |

Câu đề xuất cho Khang (II.1.1):

> Do Khang built the distance and TTC research line (range versions v4 to v13, the PC pipeline ADAS_Pipeline_v1, the v13 depth D5 and the research cues L1, OX-M and OX-S) on his own branches. D5 was ported to the app under amendment 14 and tested on the phone; it did not pass its gates, so the app keeps V2-M and EKF-h.

Cần nhóm xác nhận thêm: V2-M (range đang ship) có bắt nguồn từ priors near-face trong range v4 của Khang (commit 79225938) không? Nếu có thì ghi thêm "the shipped range V2-M comes from his range v4 study".

Sửa dòng nguồn ngoài thành: "... author Khang | private repository, branches not merged into main | cited by branch and commit".

### 10 clip trong APK — kiểm blur

Kiểm bằng ảnh ghép 8 frame mỗi clip (mỗi 5 s) và crop full-res; ảnh chỉ để trên máy, không upload.

| Clip | Kết quả |
|---|---|
| scenario_01 | **Chưa blur**: biển số xe tải phía trước đọc được ở giây 15 |
| scenario_05 | **Chưa blur**: biển số của ít nhất 4 xe đọc được ngay trên ảnh thu nhỏ |
| scenario_09 | Không thấy vùng blur; biển số xa nên không kết luận được |
| 02–04, 06–08, 10 | Chưa xem từng clip |

Không có file `<clip>.json` mà `scripts/ext75/blur_clip.py` sẽ ghi ra nếu đã chạy, và 10 clip được commit một lần (afbc219e, 2026-12-07). Kết luận: coi như cả 10 clip **chưa blur**.

Thêm một điểm: mỗi clip đi kèm `scenario_NN_gps.csv` (vĩ độ/kinh độ từng giây) nằm trong git và trong APK. README hiện chỉ cảnh báo file `s12_gps.csv.gz`.

Việc cần làm trước khi nộp hoặc phát APK: chạy `blur_clip.py` (EgoBlur) cho 10 clip, xem lại output, thay asset, rebuild APK. Sau đó mới viết câu Ethics (IV.7) và README theo đúng sự thật: "blurred with EgoBlur Gen2 and checked by eye". Câu Ethics hiện tại (v11) chỉ nói về raw video trên Drive, chưa nhắc clip trong APK.
