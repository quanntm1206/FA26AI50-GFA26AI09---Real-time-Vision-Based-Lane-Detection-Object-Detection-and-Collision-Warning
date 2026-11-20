---
title: "Ước lượng khoảng cách tới phương tiện và cảnh báo va chạm bằng camera đơn"
subtitle: "Module Khoảng cách + TTC của hệ thống ADAS — bản khoá luận"
date: "2026-11-06"
---

# Tóm tắt

**Bài toán.** Từ một camera đặt trước xe, ước lượng khoảng cách tới từng xe và người phía trước, tính thời gian đến va chạm (TTC) và phát cảnh báo hai mức (Warning, Critical). Mọi đánh giá định lượng dùng KITTI (camera của KITTI). Chưa có đánh giá có ground truth trên camera điện thoại.

**Phương pháp đề xuất: FUc**, dự phòng là **V2-M** (Hình 1):

1. **V2-M:** `Z_h = f·H_lớp / h`, với `H_lớp` là chiều cao của lớp, fit sao cho khoảng cách đo **tới mặt gần nhất của xe**, tức mốc va chạm.
2. **Cue mặt đường:** `Z_g = f·H_cam / (y_đáy − c_y)`. Cue này được **tự hiệu chỉnh theo từng camera** bằng trung vị `log(Z_g/Z_h)` trên mọi detection, **không dùng nhãn**.
3. **Gộp:** `log Z` là trung bình có trọng số `1/σ²(Z)` của hai cue. Bias và σ(Z) fit trên Train.

Không train mạng nào. Khi chưa đủ 200 detection, hoặc độ lệch camera nằm ngoài khoảng hợp lý, hệ thống tự lui về V2-M.

**Kết quả chính.** Test là KITTI Object ngày D3, n = 1.247 vật ghép được với box YOLOv10s, mốc mặt gần, CI 95% bootstrap theo 277 cụm ảnh:

| Phương pháp | AbsRel ↓ | RMSE (m) ↓ | δ<1,25 ↑ | Train mạng? |
|---|---|---|---|---|
| B1: tam giác đồng dạng, H "sách giáo khoa" | 0,0992 [0,0931; 0,1060] | 2,64 | 0,923 | không |
| V2: H hiệu dụng theo tâm xe (phiên bản đầu) | 0,1266 [0,1158; 0,1372] | 2,97 | 0,909 | không |
| V2-M: H theo mặt gần | 0,0878 [0,0819; 0,0944] | 2,36 | 0,932 | không |
| B2e: DisNet, ensemble 3 seed | 0,0711 [0,0672; 0,0757] | 2,12 | 0,958 | có |
| **FUc (đề xuất)** | **0,0707 [0,0659; 0,0762]** | 2,07 | 0,962 | không |

- **So với V2-M:** FUc tốt hơn **−0,0172**. CI đồng thời cho 12 ứng viên là [−0,0216; −0,0127], CI Bonferroni [−0,0225; −0,0129]. FUc qua cả 5 cổng khoá trước. Ước lượng điểm thắng ở cả ba ngày LODO (D1 −0,0116, D2 −0,0003, D4 −0,0234), nhưng ở D2 CI chứa 0.
- **So với baseline học máy:** FUc **ngang** DisNet ensemble, không train và giải thích được bằng hai công thức.
- **Giới hạn của kết quả:**
  - Với box ground truth, FUc không hơn V2-M trên D3: +0,0006, CI biên [−0,0020; +0,0034], CI đồng thời [−0,0030; +0,0042]. Lợi ích chủ yếu đến từ việc bù nhiễu box của detector.
  - D3 đã được mở **3 lần**, cộng một lần truy cập chỉ để phân tích (Phụ lục B).
  - **Mức bằng chứng: Moderate.**
- **TTC và cảnh báo** (detector D1, KITTI Tracking 16 chuỗi):
  - sai số TTC với vật đang tiến lại có TTC GT ≤ 1,5 s: trung vị 0,10 s, p90 0,29 s;
  - cảnh báo theo sự kiện: phát hiện 10/11 sự kiện, 7 sự kiện báo sai trong 8,6 phút video. Mẫu quá nhỏ để kết luận về tỉ lệ báo sai.
- **Hiệu năng:** module đo đầu-cuối (đọc ảnh → detector D1 + ByteTrack → khoảng cách FUc → TTC → cảnh báo) mất **p50 33,9 ms, p95 37,5 ms** trên RTX 5060 Ti.

![Hình 1. Sơ đồ FUc](figs_v7/fig_fuc_diagram.png){width=100%}

---

# Chương 1 — Bài toán và cách đánh giá

## 1.1 Bài toán và đóng góp

Hệ thống cảnh báo va chạm phía trước (FCW) bằng camera đơn cần ba đại lượng:
- khoảng cách `Z` tới vật phía trước;
- tốc độ tiến lại;
- TTC = `Z / v_tiến lại`.

**Đóng góp của module:**

1. **Chỉ ra lỗi mốc đo của cách làm phổ biến và sửa nó (V2 → V2-M).** Prior chiều cao fit theo `location.Z` của KITTI đo tới **tâm** xe. Công thức `f·H/h` thì đo tới **mặt xe nhìn thấy**. So với mặt gần, V2 báo xa hơn thực tế khoảng 9%, đúng phía không an toàn.
2. **Cue mặt đường tự hiệu chỉnh không cần nhãn, gộp theo độ bất định (FUc).** Không train mạng; ngang DisNet ensemble trên Test.
3. **Quy trình đánh giá chống tự lừa:**
   - chia dữ liệu theo ngày ghi hình;
   - protocol và cổng quyết định được commit **trước** khi chấm;
   - sổ ghi mọi lần truy cập Test;
   - bootstrap theo cụm ảnh;
   - CI có điều chỉnh khi so nhiều ứng viên;
   - kết quả âm được công bố (SVR, model depth, ước lượng tiêu cự).

## 1.2 Định nghĩa mốc khoảng cách

Ground truth là khoảng cách dọc trục camera tới **góc gần nhất** của hộp 3D KITTI:

`Z_near = Z − (l/2·|sin r_y| + w/2·|cos r_y|)`

Đây là mốc va chạm. Tài liệu tham khảo dùng điểm LiDAR ở percentile 10 trong hộp 3D [Zhu & Fang 2019; Panariello 2025], cũng là một mốc "mặt gần". Hai mốc gần nhau nhưng không trùng; §5.5 nói rõ khác biệt khi so số. Khoảng cách tới tâm xe (`location.Z`) chỉ dùng để nối với số cũ.

## 1.3 Metric

- **Khoảng cách theo từng vật** [Zhu & Fang 2019; Panariello 2025]: AbsRel, SqRel, RMSE, RMSElog, δ<1,25 / 1,25² / 1,25³, bias (sai số tương đối có dấu). Báo theo bin khoảng cách, theo lớp, theo độ khó KITTI (easy: h ≥ 40 px, không bị che, cắt ≤ 15%; còn lại là moderate) và với cả hai loại box (box GT, box YOLO).
- **TTC:**
  - sai số giây theo bin TTC GT, gồm trung vị, p90 và sai số có dấu;
  - sai số motion-in-depth `MiD = |log η̂ − log η_GT|·10⁴`, `η = 1 − Δt/TTC` [Yang & Ramanan 2020; Badki 2021].
- **FCW:** đánh giá theo sự kiện của từng track GT (recall, precision, thời gian báo trước, báo sai/giờ) và theo object-frame (precision/recall, quét ngưỡng). Định nghĩa đầy đủ ở §6.1.
- **Bất định:** bootstrap 10.000 lần theo **cụm ảnh gần trùng** (dHash, Hamming ≤ 4), vì frame liền kề không độc lập. Mỗi bảng ghi số cụm. Với pipeline thì bootstrap theo chuỗi video. So sánh hai phương pháp luôn ghép cặp trên cùng tập vật.

---

# Chương 2 — Dữ liệu và chống rò rỉ

## 2.1 Nguồn và làm sạch

| Dataset | Số mẫu | Dùng cho |
|---|---|---|
| KITTI Object training [Geiger 2012] | 7.481 ảnh, 51.865 nhãn, 4 bộ calib | khoảng cách |
| KITTI Tracking training [Geiger 2013] | 18 chuỗi, 10 Hz | TTC, cảnh báo, pipeline |

- Nhóm không thu dữ liệu riêng và không gán nhãn, nên không có Cohen's Kappa.
- **Phễu lọc** theo mức moderate của KITTI:
  - bỏ DontCare, Misc, Person_sitting;
  - box ≥ 25 px, occluded ≤ 1, truncated ≤ 0,3, `Z_near` ≥ 1 m;
  - từ 51.865 nhãn còn 22.674 vật.
- Mỗi ảnh dùng tiêu cự trong calib của chính nó (707,0–721,5 px).

## 2.2 Chia theo ngày ghi hình

Frame liền kề trong video gần như giống hệt nhau, nên chia ngẫu nhiên theo ảnh sẽ rò rỉ. Mỗi bộ calib ứng với một ngày ghi hình, và cả ngày thuộc về đúng một tập:

| Tập | Ngày (f, px) | Ảnh | Vật sau lọc |
|---|---|---|---|
| Train | D1 (721,54) | 6.057, trong đó 909 ảnh holdout chọn theo cụm dHash (0 cặp gần trùng giữa train và holdout) | 17.531 |
| Val | D2 (707,05) + D4 (718,86) | 1.066 | 3.662 |
| Test | D3 (718,34) | 358 | 1.481 |

- **Kiểm trùng:** dHash 8×8 trên toàn bộ 7.481 ảnh: 40.594 cặp gần trùng, chỉ 8 cặp nằm ở hai tập khác nhau.
- **Đánh đổi:** chỉ có 4 ngày nên không thể chia 70/15/15. Test chỉ có một ngày và 358 ảnh.
- **Thành phần Test:** 54% Pedestrian, Train chỉ 6,7%. Test không có Truck theo nhãn GT; 24 vật "Truck" trong bảng box YOLO là Van bị detector gán thành truck.
- **KITTI Tracking không độc lập với Object:** kiểm dHash cho thấy 16/18 chuỗi trùng ảnh với Train/Val, còn 0018 và 0019 trùng 66% và 60% khung với Test D3. Vì vậy kết quả trên Tracking chỉ có giá trị mô tả, và hai chuỗi 0018/0019 luôn bị loại khỏi mọi đánh giá khoảng cách.

## 2.3 Mất cân bằng

- **Theo lớp** (Train): Car 77,9%, Tram 1,5% (tỉ lệ 52,5 : 1).
- **Theo khoảng cách:** vật > 60 m chỉ 2,6%.
- Phương pháp hình học không train nên không cần cân bằng; kết quả được báo tách theo lớp và theo khoảng cách.
- DisNet dùng trọng số mẫu `1/√tần suất(lớp × bin khoảng cách)`, tính trên Train.

## 2.4 Sổ truy cập Test D3

| Lần | UTC | Loại | Nội dung |
|---|---|---|---|
| 1 | 2026-10-28 05:48 | chấm | V1, V2, DisNet (code trước review) |
| 2 | 2026-10-28 06:07 | chấm lại | cùng phương pháp, sửa lỗi cách đánh giá |
| 3 | 2026-11-05 07:39 | chấm có khoá | protocol v6 (commit `7bd82ec`): V2-M, FUc và 11 ứng viên phụ, 5 cổng |
| 3b | 2026-11-06 | chỉ phân tích | cùng tham số đã khoá: metric chuẩn, B2e, CI đồng thời; không chọn lại gì |

**Hệ quả:**
- D3 không còn là tập "chưa nhìn". Giữa lần 2 và lần 3, việc V3 (cue mặt đường gộp cố định) bị loại có dựa một phần vào số Test lần 2. FUc dùng lại ý tưởng cue mặt đường, nên có rủi ro rò rỉ ở mức thiết kế.
- Kết quả D3 vì vậy được coi là bằng chứng **Moderate**, và luôn đi kèm LODO và CI đồng thời (§5.3).

---

# Chương 3 — Phương pháp

## 3.1 Mô hình pinhole và V2-M

- **Công thức:** vật cao `H` ở khoảng cách `Z` cho ảnh cao `h = f·H/Z`, nên `Z = f·H/h`. Chỉ `H` là chưa biết.
- **V2-M** dùng một chiều cao cho mỗi lớp: `H_lớp = trung vị(Z_near·h/f)` trên Train D1 trừ holdout.
  - Kết quả (m): Car 1,544; Van 2,053; Truck 2,881; Pedestrian 1,717; Cyclist 1,761; Tram 3,629.
  - Các giá trị này gần chiều cao thật trung bình (Car 1,510), nên H có nghĩa vật lý.
- **Vì sao V2 (H fit theo tâm xe, Car 1,712) sai:** nhãn đo tới tâm hộp 3D, còn ảnh cho thấy mặt gần.
  - Tỉ số `Z·h/(f·H)` của Car theo tâm giảm từ 1,30 (0–10 m) xuống 1,06 (40–60 m). Theo mặt gần, tỉ số này phẳng quanh 1,01.
  - Lời giải thích "phối cảnh" ở bản trước là sai và đã được đính chính.
- **Ngân sách lỗi của V2-M** (Val, mốc mặt gần; `results/20261030T094659Z_audit_accuracy` → `a2`; ba bước đầu trên mọi vật đã lọc, bước cuối ghép cặp trên vật được YOLO ghép, nên tổng không bằng đúng AbsRel 0,0831), cộng dồn từng bước:
  - dùng chiều cao thật của từng xe: 0,0139;
  - thay bằng chiều cao trung vị lớp: **+0,0527**;
  - sai lớp: +0,0017;
  - box YOLO thay box GT: +0,0142.

## 3.2 Cue mặt đường tự hiệu chỉnh

- **Công thức:** với vật đứng trên đường phẳng, điểm chạm đất ở hàng `y_đáy` cho `Z_g = f·H_cam/(y_đáy − c_y)` [Stein 2003]. KITTI có `H_cam` = 1,65 m.
- **Không phụ thuộc chiều cao vật,** nhưng:
  - nhạy với pitch và đường chân trời: `δZ/Z ≈ Z·δθ/H_cam`;
  - không dùng được khi đáy box chạm mép ảnh (bỏ khi cách mép ≤ 3 px).
- **Tự hiệu chỉnh:**
  - với mỗi camera, `offset = trung vị log(Z_g/Z_h)` trên mọi detection cao ≥ 25 px, rồi `Z_g' = Z_g·e^(−offset)`;
  - không dùng nhãn: ước lượng chạy trên chính các detection lúc vận hành;
  - offset hấp thụ chính xác sai số của `H_cam` (Bảng 5.6) và phần lệch cố định của đường chân trời.
- **Tiền lệ:** Dubská et al. [2014] đặt scale camera giao thông bằng trung vị kích thước xe; Song & Chandraker [2014] đặt scale SfM bằng chiều cao camera.
- **Hạn chế cố hữu:** offset neo vào V2-M nên kế thừa bias của V2-M.

## 3.3 Gộp theo độ bất định (FUc)

- Mỗi cue `i` có bias `b_i` = trung vị lỗi log, và độ phân tán `σ_i(Z) = a_i + b_i·Z`. Độ phân tán là độ lệch chuẩn robust theo bin khoảng cách, fit đường thẳng. Tất cả fit trên Train D1 trừ holdout, box YOLO.
- **Công thức gộp:**
  `log Z_FUc = Σ w_i (log Z_i − b_i) / Σ w_i`, với `w_i = 1/σ_i(Z_i)²`.
- **Tham số đã fit:**
  - V2-M: σ ≈ 0,088 (gần như hằng);
  - mặt đường: σ ≈ 0,062 + 0,0032·Z, tức chính xác ở gần, kém ở xa.
- Ý tưởng gộp nhiều cue theo độ bất định lấy từ MonoFlex [Zhang 2021] và GUPNet [Lu 2021].
- Lỗi log của hai cue gần như không tương quan (Pearson 0,07 với box YOLO, Val), nên giả định độc lập của trọng số `1/σ²` được dữ liệu ủng hộ.

## 3.4 TTC và cảnh báo

- **TTC theo scale-change** [Dagan 2004]: vì `Z ∝ 1/h` nên `TTC = 1/(d ln h/dt)`, ước lượng bằng hồi quy trên 5 frame (0,5 s ở 10 Hz). `H` triệt tiêu, nên TTC **không phụ thuộc prior chiều cao**, kể cả khi đổi V2 → V2-M → FUc. Đây là hệ quả của công thức, không phải phát hiện thực nghiệm.
- **Cảnh báo:**
  - Warning khi TTC ≤ 2,7 s, Critical khi TTC ≤ 1,5 s (lựa chọn thiết kế);
  - chỉ xét vật trong hành lang `|X| ≤ 1,75 m`.
  - Vị trí ngang `X` tính bằng prior cũ theo tâm xe (quy tắc L1, `ADAS_Pipeline_v1/protocols/protocol_e1c_corridor.json`), để đổi prior không làm đổi hành lang.

## 3.5 Baseline

- **B1:** `f·H/h` với H cố định (Car 1,5; Van 2,0; Truck 3,0; Tram 3,5; Pedestrian/Cyclist 1,75 m).
- **B2/B2e:** DisNet [Haseeb 2018]:
  - MLP 3×100, đầu vào `1/h, 1/w, 1/đường chéo` (tương đối theo ảnh) và kích thước trung bình lớp;
  - 3 seed, early-stop trên holdout, target là `Z_near`;
  - B2e là trung bình của 3 seed;
  - dùng **lớp GT** cả khi box là box YOLO, đúng như paper, nên đây là cận trên lạc quan.
- **V2:** prior theo tâm xe (phiên bản đầu), giữ để so.

---

# Chương 4 — Thiết lập thí nghiệm

- **Phần cứng và phần mềm:** Intel i5-14400F, RTX 5060 Ti 16 GB, Windows 11, Python 3.11. Package đã pin trong `requirements-venv*.txt`.
- **Detector cho bảng khoảng cách:** YOLOv10s (imgsz 640, conf 0,25), ghép với GT bằng IoU ≥ 0,5 theo kiểu tham lam một-một. Tỉ lệ vật được ghép: Val 82,0%, Test 84,2%.
- **Detector trong pipeline:** D1 (YOLOv8s, 960, BDD).
- **Quy trình chọn phương pháp (v6):**
  1. siêu tham số chọn trên holdout D1;
  2. ứng viên chọn trên Val (D2 + D4);
  3. LODO trên D1/D2/D4 làm cổng G3;
  4. commit protocol (`protocols/protocol_v6.json`);
  5. chấm D3 một lần.
- **Cổng chấp nhận FUc thay V2-M:**

  | Cổng | Điều kiện |
  |---|---|
  | G1 | CI của Δ < 0 |
  | G2 | Δ ≤ −0,005 |
  | G3 | thắng ≥ 2/3 fold LODO |
  | G4 | bin 0–20 m không xấu hơn +0,005 |
  | G5 | < 1 ms/vật trên CPU |

- **Ứng viên:** 12, gồm mặt đường, model depth Depth Anything V2 Small (lấy theo từng vật, theo scale khung, bản tự hiệu chỉnh) và các cách gộp.
- **Diễn biến minh bạch:** FUc được thêm **sau** khi thấy kết quả Val lần đầu. Lúc đó cue mặt đường chưa hiệu chỉnh lệch +19% ở D2/D4. Số Val của FUc vì vậy lạc quan.
- **Tái lập:**
  - mọi số đọc từ JSON trong `results/`, kèm `MANIFEST.json` chứa SHA-256;
  - `scripts/91_verify_reproduce.py` chạy lại toàn bộ bước chọn và LODO từ đầu vào đã ghim: **155/155 số khớp**;
  - hướng dẫn trong `REPRODUCE.md`.

---

# Chương 5 — Kết quả khoảng cách

## 5.1 Test D3 (bảng chính)

Nguồn: `results/20261106T151433Z_test3_analysis/test3_analysis.json` (truy cập 3b, cùng tham số đã khoá; số AbsRel trùng với lần 3).

**Box YOLO** (n = 1.247 vật, 277 cụm):

| Phương pháp | AbsRel [CI] | SqRel | RMSE | RMSElog | δ<1,25 | δ<1,25² | Bias |
|---|---|---|---|---|---|---|---|
| B1 | 0,0992 [0,0931; 0,1060] | 0,289 | 2,64 | 0,130 | 0,923 | 0,990 | +0,039 |
| V2 | 0,1266 [0,1158; 0,1372] | 0,396 | 2,97 | 0,143 | 0,909 | 0,996 | +0,106 |
| V2-M | 0,0878 [0,0819; 0,0944] | 0,235 | 2,36 | 0,119 | 0,932 | 0,990 | +0,040 |
| B2e | 0,0711 [0,0672; 0,0757] | 0,177 | 2,12 | 0,095 | 0,958 | 0,998 | +0,024 |
| F3c (phụ, có model depth) | 0,0710 [0,0656; 0,0771] | 0,167 | 2,04 | 0,094 | 0,970 | 0,999 | +0,025 |
| **FUc** | **0,0707 [0,0659; 0,0762]** | 0,175 | 2,07 | 0,096 | 0,962 | 0,998 | +0,028 |

**Box GT** (cùng tập vật):

| Phương pháp | AbsRel [CI] | RMSE | δ<1,25 | Bias |
|---|---|---|---|---|
| B1 | 0,0557 [0,0519; 0,0594] | 1,91 | 0,937 | −0,011 |
| V2-M | 0,0573 [0,0540; 0,0607] | 1,76 | 0,944 | −0,008 |
| B2e | 0,0685 [0,0650; 0,0725] | 1,88 | 0,974 | −0,026 |
| FUc | 0,0579 [0,0548; 0,0614] | 1,60 | 0,976 | −0,006 |
| F3c | 0,0530 [0,0497; 0,0565] | 1,53 | 0,985 | +0,003 |

**Cổng** (lần 3, protocol `7bd82ec`):

| Cổng | Số đo | Kết quả |
|---|---|---|
| G1 | FUc − V2-M = −0,0172 [−0,0207; −0,0141] | PASS |
| G2 | −0,0172 ≤ −0,005 | PASS |
| G3 | 3/3 ngày | PASS |
| G4 | bin 0–20 m: −0,0250 | PASS |
| G5 | 0,0027 ms/vật (p95) | PASS |

**Đọc kết quả:**
- **Với box YOLO,** FUc ngang B2e và F3c, và tốt hơn V2-M rõ rệt.
- **Với box GT,** FUc ngang V2-M. B1 với H sách giáo khoa còn hơi tốt hơn V2-M (0,0557 so với 0,0573; trên Val cũng vậy: 0,0635 so với 0,0669). Như vậy fit H theo dữ liệu chủ yếu giúp khi có lỗi box và lỗi lớp của detector, còn "chiều cao đúng" của từng lớp không quyết định.
- **B2e kém hình học khi dùng box GT,** nên DisNet chủ yếu học cách bù lỗi box YOLO.

![Hình 2. Sai số theo khoảng cách trên D3, box YOLO](figs_v7/fig_error_by_distance_d3.png){width=85%}

## 5.2 Val và từng ngày (LODO)

**Val** (D2 + D4, box YOLO, n = 3.002, 419 cụm; `results/20261106T150959Z_v7_analysis`):

| Phương pháp | AbsRel [CI] | RMSE | δ<1,25 | Bias |
|---|---|---|---|---|
| B1 | 0,0846 [0,0766; 0,0930] | 2,96 | 0,925 | +0,009 |
| V2 | 0,1210 [0,1042; 0,1362] | 3,61 | 0,888 | +0,089 |
| V2-M | 0,0831 [0,0741; 0,0921] | 2,90 | 0,930 | +0,013 |
| B2e | 0,0861 [0,0825; 0,0903] | 2,66 | 0,962 | +0,003 |
| FUc | 0,0733 [0,0626; 0,0844] | 2,63 | 0,950 | +0,024 |

CI theo cụm ở đây rộng hơn CI theo frame dùng trong các phiên bản trước, vì frame liền kề không độc lập.

**Từng ngày** (fit trên hai ngày còn lại; D3 là số ở §5.1):

| Ngày | n (cụm) | V2-M | FUc | Δ [CI] |
|---|---|---|---|---|
| D1 | 16.107 (4.506) | 0,1001 | 0,0886 | −0,0116 [−0,0129; −0,0103] |
| D2 | 1.761 (170) | 0,0788 | 0,0785 | −0,0003 [−0,0045; +0,0041] |
| D4 | 1.241 (249) | 0,0892 | 0,0658 | −0,0234 [−0,0259; −0,0211] |
| D3 (Test) | 1.247 (277) | 0,0878 | 0,0707 | −0,0172 [−0,0207; −0,0141] |

Lợi ích không đều giữa các ngày: D2 gần 0. Với chỉ 4 ngày, phương sai giữa các ngày hầu như không ước lượng được [Cameron & Miller 2015], nên bảng này được trình bày để người đọc tự thấy độ dao động.

## 5.3 Điều chỉnh vì so nhiều ứng viên

- **Bối cảnh:** trên D3 có 12 ứng viên so với V2-M.
- **CI FUc − V2-M theo ba cách** (box YOLO):
  - CI đồng thời max-|t| (t tới hạn 2,65): [−0,0216; −0,0127];
  - CI Bonferroni: [−0,0225; −0,0129];
  - cả hai vẫn âm.
- **Các ứng viên dùng model depth:** chỉ F3c cũng có CI đồng thời âm (−0,0168 [−0,0229; −0,0107]). Các ứng viên còn lại (FM, SS, FFc, ...) không hơn hoặc xấu hơn V2-M.
- **Phần chưa điều chỉnh được:** việc FUc được thêm sau khi thấy Val, và việc D3 đã dùng trước đó (§2.4).

## 5.4 Theo lớp và độ khó (D3, box YOLO)

| Nhóm | n | V2-M | FUc | B2e |
|---|---|---|---|---|
| Car | 552 | 0,0834 | 0,0620 | 0,0795 |
| Pedestrian | 669 | 0,0885 | 0,0737 | 0,0613 |
| "Truck" (Van bị gán thành truck) | 24 | 0,1497 | 0,1774 | 0,1364 |
| Easy | 795 | 0,0826 | 0,0607 | 0,0641 |
| Moderate | 452 | 0,0970 | 0,0881 | 0,0835 |

- FUc tốt nhất với Car; DisNet tốt nhất với người đi bộ.
- FUc xấu hơn với "Truck", nhưng chỉ 24 mẫu. Các nhóm dưới khoảng 100 mẫu chỉ có giá trị mô tả.

## 5.5 Split chuẩn 3.712/3.769 (danh sách ảnh của repo frustum-pointnets, theo cách chia nửa-nửa của [Chen 2015])

- **Mục đích:** để so với Zhu & Fang (2019) và DistFormer (2025), dựng thêm bảng trên split 3DOP [Chen 2015].
- **Khác biệt với hai paper:**
  - bỏ ảnh của D3 khỏi cả hai danh sách;
  - dùng bộ lọc moderate;
  - mốc là mặt gần của hộp 3D.
- **Kết quả** (Val, box GT; `results/20261106T151542Z_standard_split`):
  - B1 0,0646, V2-M 0,0692, FUc 0,0666;
  - riêng Car: V2-M 0,0607, FUc 0,0615.
- **Số của các paper** trên cùng split, box GT, mốc percentile 10 của LiDAR:
  - Zhu & Fang: Car 0,150–0,161;
  - DistFormer: Car khoảng 0,10, mọi lớp 0,104.
- **Đọc đúng mức:** số của nhóm thấp hơn nhiều, nhưng **không so trực tiếp được**. Bộ lọc moderate bỏ vật khó và vật xa, còn mốc thì khác. Chênh lệch này phần lớn do giao thức đánh giá, giống chính bảng của DistFormer cho DisNet 0,253 trong khi nhóm đo DisNet khoảng 0,08.

## 5.6 Vì sao FUc giúp khi dùng box YOLO

Nguồn: `v7_analysis.json` → `mechanism_val`.

**Lỗi box YOLO so với box GT** (Val):

| Cạnh | Lệch trung vị | Độ lệch chuẩn robust |
|---|---|---|
| Trên | +1,2 px | 2,1 px |
| Đáy | −0,7 px | 3,2 px |

Chiều cao box YOLO lệch tương đối −2,9% ± 7,5%.

**Nhiễu tổng hợp lên box GT** (Hình 3):
- Thêm nhiễu cạnh trên σ = 2 px: V2-M tăng 0,0669 → 0,0720, FUc chỉ 0,0576 → 0,0621.
- Nhiễu cạnh đáy làm cả hai cùng xấu đi.

Cue mặt đường không dùng cạnh trên, nên làm giảm ảnh hưởng của lỗi cạnh trên.

![Hình 3. Nhiễu cạnh box và sai số (Val, box GT)](figs_v7/fig_box_jitter.png){width=100%}

**Độ nhạy theo thông số camera** (Val, box YOLO, AbsRel):

| Thay đổi | GPc (mặt đường, đã hiệu chỉnh) | FUc |
|---|---|---|
| Danh nghĩa | 0,186 | 0,0733 |
| H_cam × 0,9 hoặc × 1,1 | 0,186 | 0,0733 (offset hấp thụ hết) |
| Pitch +0,25° / −0,25° | 0,233 / 0,165 | 0,0744 / 0,0732 |
| Pitch +0,5° / −0,5° | 0,279 / 0,149 | 0,0766 / 0,0746 |

Mặt đường đứng riêng rất kém (0,186) và nhạy với pitch, nhưng FUc ổn định, vì trọng số dồn về V2-M ở xa.

**Lệch cộng phụ thuộc khoảng cách:** hồi quy `Z_g' − Z_near` theo `Z_near` cho hệ số chặn −3,9 m và độ dốc +0,32 (Car). Như vậy chỉ một offset nhân không mô tả hết lỗi của cue mặt đường; mô hình `a + b·Z` cho offset là hướng cải tiến.

**Độ hội tụ của offset và lớp dùng để neo** (Hình 4):
- Offset cần khoảng **200 detection** để sai số p95 xuống khoảng 3–4%; với 50 detection còn khoảng 8–9% (D4 / D2). Pipeline vì vậy dùng ngưỡng khởi động 200.
- Neo offset chỉ bằng Car cho D2 lệch +28%, so với +13% khi dùng mọi lớp. Kết quả nhạy với cách chọn neo.

![Hình 4. Offset theo camera và độ hội tụ](figs_v7/fig_camera_offsets.png){width=100%}

## 5.7 Kết quả âm

| Hướng | Kết quả | Kết luận |
|---|---|---|
| SVR theo Tomas 2023 (tam giác + đặc trưng box) | LODO gộp xấu hơn V2-M +0,0026 [+0,0017; +0,0034]; trượt 4/6 cổng (v4) | Loại |
| Depth Anything V2 Metric Outdoor Small, lấy theo vật (FM) | Val 0,1438; D3 0,1590 | Loại; khớp với khoảng 0,27 cho DAv2-B/L trong bảng của DistFormer |
| Scale theo khung từ các vật khác (SS) | Val 0,1616 | Loại (giả thuyết của nhóm, kết quả âm) |
| Gộp thêm model depth (F3c) | D3 0,0710, ngang FUc; tốn khoảng 100 ms/ảnh GPU | Không dùng (chi phí) |
| Ước lượng tiêu cự từ ảnh (điểm tụ, hai khung, bundle adjustment) | G1–G3 FAIL; chỉ 1/15 chuỗi trả số, sai −3,4% | Không dùng; giữ hiệu chỉnh bằng bàn cờ |
| V3: mặt đường gộp với trọng số cố định, mốc tâm | Không giúp | Thay bằng FUc (gộp theo độ bất định + tự hiệu chỉnh) |

---

# Chương 6 — TTC và cảnh báo va chạm

## 6.1 Thiết lập

- **Dữ liệu:** pipeline cuối (detector D1 + ByteTrack), KITTI Tracking 16 chuỗi (bỏ 0018/0019). Tổng 8,6 phút video.
- **TTC GT:** `Z_near(t)` của nhãn 3D, hồi quy trên 5 frame cùng cửa sổ với dự đoán. Vì vậy sai số đo được gồm cả nhiễu nhãn. Chỉ xét vật đang tiến lại với TTC GT trong (0,1; 10] s.
- **Định nghĩa FCW:**
  - **Sự kiện GT:** một track GT trong hành lang (`|X_GT| ≤ 1,75 m`) có TTC GT ≤ 2,7 s; thời điểm bắt đầu là frame đầu tiên thoả.
  - **Phát hiện:** cũng track đó có mức ≥ Warning và được dự đoán trong hành lang.
  - **Thời gian báo trước** = thời điểm bắt đầu của GT − frame cảnh báo đầu tiên.
  - **Sự kiện báo sai:** track có cảnh báo nhưng không có sự kiện GT.

## 6.2 Sai số TTC

Nguồn: `results/20261106T152526Z_ttc_standard`. Độ phủ 96,4% số frame có TTC GT. MiD trung vị 50, trung bình 109.

| TTC GT (s) | n | Trung vị \|sai số\| (s) | p90 (s) | Sai số có dấu trung bình (s) | MiD trung bình |
|---|---|---|---|---|---|
| 0–1,5 | 2.153 | 0,10 | 0,29 | +0,14 | 201 |
| 1,5–2,7 | 2.074 | 0,18 | 0,69 | +0,16 | 76 |
| 2,7–5 | 2.202 | 0,53 | 2,02 | +0,40 | 75 |
| 5–10 | 1.657 | 1,48 | 5,25 | +0,74 | 75 |

- TTC dự đoán thường **muộn hơn** GT (sai số dương), tức cảnh báo trễ.
- Sai số tính bằng giây tăng mạnh khi TTC lớn. MiD thì ổn định (khoảng 75) ngoài vùng gần va chạm, đúng như kỳ vọng với một ước lượng tỉ lệ.

## 6.3 Cảnh báo

**Theo sự kiện:**
- 11 sự kiện GT, phát hiện 10 (recall 0,91);
- 7 sự kiện báo sai, precision 0,59;
- thời gian báo trước: trung vị 0 s, p90 1,6 s; 50% sự kiện được báo trước hoặc đúng lúc TTC GT xuống dưới 2,7 s.
- 11 sự kiện trong 8,6 phút là **quá ít để kết luận về tỉ lệ báo sai** (tương đương khoảng 49 sự kiện báo sai/giờ, nhưng chỉ từ 7 sự kiện).

**Theo object-frame,** hành lang cố định: precision 0,706, recall 0,713, 3,73 object-frame báo sai/phút. Con số này giống hệt prior cũ nhờ quy tắc L1.

**Quét ngưỡng dự đoán** (GT cố định TTC ≤ 2,7 s; Hình 5):
- precision cao nhất 0,725 ở ngưỡng 2,4 s (recall 0,54);
- ở ngưỡng thiết kế 2,7 s: precision 0,71, recall 0,71.

![Hình 5. Sai số TTC theo bin và đường precision-recall theo ngưỡng](figs_v7/fig_ttc_standard.png){width=100%}

## 6.4 So với ngưỡng trong chuẩn

**Các ngưỡng trong chuẩn:**
- **NHTSA, bài thử xác nhận FCW của NCAP:** cảnh báo phải phát khi TTC ≥ 2,1 s (xe trước đứng yên), ≥ 2,4 s (xe trước giảm tốc 0,3 g), ≥ 2,0 s (xe trước chậm hơn); mỗi kịch bản 7 lần thử, đạt ≥ 5.
- **Euro NCAP 2026 (Crash Avoidance, Frontal Collisions v1.2):** mức xanh khi TTC lúc cảnh báo ≥ 1,7 s trong các kịch bản chấm theo TTC.

**Đối chiếu với thiết kế:**
- Ngưỡng Warning 2,7 s cao hơn các mốc trên, tức đủ sớm nếu TTC ước lượng đúng.
- Nhưng TTC dự đoán trễ trung bình khoảng 0,15 s ở vùng 1,5–2,7 s. Ngưỡng Critical 1,5 s thấp hơn mọi mốc nên chỉ dùng làm mức khẩn.
- KITTI là dữ liệu phát lại, không phải bài thử trên đường thử: không có xe mục tiêu điều khiển, không có quy trình 7 lần thử. Phần này **không chứng nhận** gì theo NCAP.

## 6.5 THW

- **Sai số tương đối của THW** = sai số tương đối của Z xe dẫn đầu, nếu tốc độ xe đúng.
- **Trên KITTI** (2.483 frame có xe dẫn đầu; V2 từ `ADAS_Pipeline_v1` E1d, V2-M và FUc từ E1e): V2 0,1011, V2-M 0,0550, FUc 0,0501. Chênh FUc − V2-M có CI [−0,0158; +0,0066], chưa phân giải được.
- **THW tuyệt đối** cần tốc độ xe (OXTS), hiện **chưa có** trong bản dữ liệu dùng ở đây.

---

# Chương 7 — Tích hợp và hiệu năng

- **Tích hợp vào `ADAS_Pipeline_v1`** (kết quả JSON ở `results/` của nhánh này): nhánh `exp/range-v6`, gồm prior V2-M, quy trình hành lang L1 và FUc. FUc nằm trong `adas.range_fusion.GroundFusion`, bật bằng `range.fusion_gp.enabled`. Mỗi vật mang trạng thái `fuc_status`:
  - `warmup`: dưới 200 detection, dùng V2-M;
  - `fused`;
  - `offset_rejected`: exp(offset) ngoài [0,7; 1,4], dùng V2-M.
- **Pipeline trên D1, 16 chuỗi:** V2-M 0,0894 → FUc 0,0772, Δ −0,0122 [−0,0201; −0,0024] (bootstrap theo chuỗi); FUc được dùng ở 84% vật.
- **Độ trễ đầu-cuối** (`ADAS_Pipeline_v1/results/20261106T151956Z_latency_pc` trên nhánh `exp/range-v6`, 300 frame KITTI sau 50 frame warm-up, RTX 5060 Ti):

  | Bước | p50 (ms) | p95 (ms) |
  |---|---|---|
  | Đọc ảnh PNG | 12,8 | 13,7 |
  | D1 + ByteTrack | 20,3 | 23,0 |
  | Khoảng cách FUc + TTC + hành lang | 1,1 | 1,8 |
  | **Tổng (đo trực tiếp đầu-cuối, không phải cộng các dòng trên)** | **33,9** | **37,5** |

  - Tốc độ khoảng 29 FPS, đủ cho camera 10 Hz.
  - Pipeline đầy đủ có cả nhánh làn: e2e p50 116 ms ở chế độ song song (run `20261106T151843Z_latency_pc`). Nhánh làn chậm hơn lần đo ngày 2026-10-28 (cả pipeline p50 18,5 ms); nguyên nhân khả dĩ là ONNX Runtime chạy trên CPU, nằm ngoài module này và cần kiểm riêng.
- **Trên điện thoại:**
  - app Android chưa có FUc;
  - quy tắc L1 đã có trong app nhưng mới chỉ được biên dịch, **chưa chạy trên A73**.

---

# Chương 8 — Thảo luận và hạn chế

1. **Chỉ KITTI.**
   - Một rig camera, 4 ngày ghi hình, `H_cam` = 1,65 m, xe châu Âu.
   - Chưa có ground truth khoảng cách trên camera điện thoại, nên **không kết luận gì về A73**.
   - Prior chiều cao theo lớp cũng có thể không hợp với xe ở Việt Nam (SUV, bán tải, xe máy).
2. **D3 đã dùng nhiều lần** (§2.4). FUc được thêm sau khi thấy Val. Tính tới cả hai điều này, mức bằng chứng là Moderate.
3. **Box GT không hưởng lợi trên D3.** FUc nên được hiểu là "bền với nhiễu box của detector", không phải "giải quyết sai số chiều cao từng xe". Lỗi chiều cao từng xe (+0,053) vẫn là nguồn lỗi lớn nhất.
4. **Tự hiệu chỉnh:**
   - neo vào V2-M nên kế thừa bias của V2-M;
   - cần khoảng 200 detection;
   - nhạy với lớp dùng để neo;
   - chưa mô hình lỗi phụ thuộc khoảng cách (§5.6);
   - giả định đường phẳng: dốc và phanh gấp trong từng khung không được bù.
5. **TTC và FCW:** TTC GT dùng cùng cửa sổ 5 frame như dự đoán; chỉ có 11 sự kiện; KITTI ít tình huống va chạm thật.
6. **Lớp ít mẫu:** Truck, Tram và Cyclist có quá ít mẫu trên Test để kết luận.
7. **KITTI Tracking không độc lập** với KITTI Object (§2.2). Kết quả pipeline chỉ có giá trị mô tả.

---

# Chương 9 — Kết luận và hướng phát triển

**Kết luận:**
- Module ước lượng khoảng cách tới mặt gần của phương tiện bằng **FUc**:
  - hình học thuần, không train;
  - AbsRel 0,0707 trên Test D3 với box detector;
  - tốt hơn V2-M 0,017 (CI đồng thời âm);
  - ngang DisNet ensemble;
  - khoảng 2 µs/vật.
- TTC theo scale-change độc lập với prior chiều cao, cho sai số trung vị 0,10 s khi TTC GT ≤ 1,5 s.
- Trên KITTI, module đáp ứng thời gian thực.

**Việc tiếp theo, theo thứ tự giá trị:**

1. **Đo trên A73 với ground truth** (protocol ở Phụ lục D):
   - laser rangefinder, xe mục tiêu ở 5–50 m, ≥ 100 lần đo ở nhiều vị trí;
   - báo Bland–Altman theo tỉ số và AbsRel theo khoảng cách;
   - đây là tập kiểm tra sạch đầu tiên cho camera thật.
2. **Tốc độ xe từ OXTS** để chấm THW tuyệt đối và TTC dựa trên tốc độ xe.
3. **Mô hình lỗi mặt đường `a + b·Z`** và pitch theo khung (IMU điện thoại, điểm tụ làn).
4. **Giảm lỗi chiều cao từng xe:** đầu dự đoán kích thước và độ bất định (GUPNet, MonoRCNN). Hướng này cần train và cần tập kiểm tra mới.

---

# Phụ lục A — Lịch sử phương pháp

| Phiên bản | Ngày | Nội dung | Số chính | Trạng thái |
|---|---|---|---|---|
| V1 | 10-28 | H = trung vị dim_h, lớp từ YOLO | Val YOLO 0,1019 (mốc tâm) | thay bằng V2 |
| V2 | 10-28 | H hiệu dụng theo tâm xe | Test lần 2: 0,0781 (mốc tâm); D3 theo mặt gần 0,1266 | sai mốc, thay bằng V2-M |
| V3 | 10-28 | V2 + mặt đường, trọng số cố định | không giúp | loại |
| V2-M | 10-30 | H theo mặt gần | Val 0,0831; D3 0,0878 | dự phòng |
| SVR (v4) | 10-30 | theo Tomas 2023 | LODO xấu hơn | loại |
| Tiêu cự (v5) | 11-03 | f từ ảnh | G1–G3 FAIL | loại |
| FUc (v6) | 11-05 | V2-M + mặt đường tự hiệu chỉnh | D3 0,0707 | **đề xuất** |

Chi tiết từng bước (nhật ký thí nghiệm): `report/report.md`, các Chương III, V, VI, VII.

# Phụ lục B — Sổ truy cập Test

| File | Nội dung |
|---|---|
| `results/TEST_OPENED_1st_prefix.json` | lần 1 |
| `results/TEST_OPENED.json` | lần 2 |
| `results/TEST_OPENED_3rd.json` | lần 3: protocol commit, SHA danh sách 358 ảnh, danh sách mô hình |
| `results/TEST_ANALYSIS_3b.json` | 3b: truy cập chỉ phân tích, ghi kèm kết quả kiểm tái lập DisNet trên Val (lệch 0,0) |

Mọi file kết quả có SHA-256 trong `results/MANIFEST.json`.

# Phụ lục C — Kết quả âm chi tiết

Xem `report/report.md`:
- Chương V: SVR, CARLA, độ lặp lại;
- Chương VI: ước lượng tiêu cự;
- Chương VII §7.4: model depth, scale theo khung.

# Phụ lục D — Protocol thu ground truth trên A73 (chưa thực hiện)

1. Bãi đỗ phẳng. Gắn điện thoại đúng như khi lái xe. Đo `H_cam` bằng thước, ghi pitch từ IMU.
2. Xe mục tiêu đỗ ở 5, 7,5, 10, 15, 20, 25, 30, 40, 50 m, đo tới mặt sau bằng máy đo laser (ghi model và độ chính xác của máy). Mỗi khoảng cách thử 3 vị trí ngang (làn mình, ±1 làn) và 2–3 loại xe.
3. Ghi video ở chế độ quay của app; dùng intrinsics hiệu chỉnh bằng bàn cờ.
4. Cỡ mẫu: ≥ 100 vị trí độc lập. Muốn phân giải chênh 0,015 AbsRel giữa hai phương pháp thì cần khoảng 200 vị trí.
5. Báo cáo:
   - AbsRel theo khoảng cách;
   - Bland–Altman theo tỉ số;
   - bootstrap theo vị trí;
   - offset tự hiệu chỉnh đo được, so với lệch dự đoán từ pitch.

# Phụ lục E — Tái lập

`REPRODUCE.md`, `scripts/README.md`. Kiểm nhanh không mở Test:

```bash
python scripts/91_verify_reproduce.py
```

Kết quả mong đợi: 155/155 số khớp.

# Phụ lục F — Sử dụng công cụ AI

Trong quá trình làm module, nhóm dùng trợ lý AI (Claude Code) để:
- viết và kiểm tra mã;
- tìm và tóm tắt tài liệu;
- rà soát số liệu.

Mọi số trong báo cáo được đọc từ file kết quả có SHA-256; mọi quyết định phương pháp do người thực hiện duyệt. Các lần rà soát tự động (review code, đối chiếu số) là công cụ hỗ trợ, không thay cho kiểm chứng của người.

# Phụ lục G — v8: phân loại loại xe cho chiều cao, và Kalman cho TTC

Làm sau khi khoá luận chính đã chốt (2026-11-09). **Không mở Test D3**; mọi số ở đây là Val, LODO và các chuỗi Tracking, nên không thay số nào ở Chương 5–7. Protocol khoá trước khi chấm: `protocols/protocol_v8_vtype.json`, `protocols/protocol_v8_ttc_kf.json`. Kết quả: `results/` (ghim trong `protocols/inputs.json`).

## G.1 Câu hỏi

1. Một bộ phân loại kiểu dáng xe nhỏ, chạy được trên điện thoại, có giúp chọn chiều cao xe tốt hơn prior chung của V2-M, và vì thế giảm sai số khoảng cách không?
2. Bộ lọc Kalman trên tỉ lệ box có làm TTC bớt giật khi box rung mà không làm cảnh báo trễ không?

## G.2 Dữ liệu và bộ phân loại

- **VTID2** [24]: 4.793 ảnh, 5 lớp (Hatchback, Other, Pickup, Sedan, SUV), ảnh CCTV cổng trường ở Thái Lan. Có rất nhiều ảnh gần trùng của cùng một xe (dHash, Hamming ≤ 6: 7.895 cặp, 1.661 cụm). Chia theo cụm và phân tầng theo lớp, tỉ lệ 70/15/15. Không ảnh val/test nào cách ảnh train ≤ 6.
- **Chiều cao theo loại** (`protocols/vehicle_type_heights.json`, khoảng 30 mẫu xe bán ở VN/TH, mỗi số có URL nguồn): Sedan 1,47 m; Hatchback 1,50 m; SUV 1,69 m; Pickup 1,81 m. Lớp "Other" là lớp từ chối.
- **Mô hình:** MobileNetV4-Conv-S [25] và EfficientNet-Lite0, pretrained ImageNet (timm 1.0.31).
  - Train 30 epoch; augmentation kiểu dashcam (thu nhỏ rồi phóng lại, JPEG, blur, ánh sáng, che một phần); sampler cân bằng lớp; 3 seed.
  - Hiệu chỉnh độ tin cậy bằng temperature scaling [26] trên val.

| Backbone | Val macro-F1 (TB 3 seed) | Test macro-F1 | Test accuracy |
|---|---|---|---|
| MobileNetV4-Conv-S (2,50 M tham số) | 0,956 | 0,925 ± 0,006 | 0,936 |
| EfficientNet-Lite0 | 0,957 | 0,932 ± 0,007 | 0,942 |

- **Chọn model:** hai backbone chênh nhau ≤ 0,01 trên val, nên theo protocol chọn MobileNetV4. Seed triển khai là s41.
  - F1 test theo lớp: Hatchback 0,82; Sedan 0,91; SUV 0,93; Pickup 0,99; Other 0,99.
  - ECE: 0,060 trước hiệu chỉnh, 0,028 sau (T = 0,62).
- **Export ONNX:**

  | Bản | Kích thước | Độ trễ, CPU PC 1 thread | Test accuracy |
  |---|---:|---:|---:|
  | fp32 | 9,5 MB | 3,2 ms/crop | 0,939 |
  | int8 static QDQ | 2,7 MB | **1,9 ms/crop** | 0,929 (−0,97 điểm) |

  - Phương pháp calib int8 chọn trên val.
  - Top-1 int8 trùng fp32 ở 97,9% ảnh, thấp hơn ngưỡng 98% đặt trước một chút.

## G.3 Trên ảnh dashcam: bộ phân loại không chuyển miền được

Crop box GT các xe Car/Van/Truck của KITTI (holdout D1 và Val). Kiểm theo chiều cao thật `dim_h`, không cần nhãn loại xe.

| | Holdout D1 | Val |
|---|---|---|
| Tỉ lệ bị gán "Pickup" | 85% | 72% |
| η² (tỉ lệ phương sai `dim_h` do loại dự đoán giải thích, chỉ Car) | 0,012 | 0,077 |
| Sai số chiều cao, prior chung | 0,068 | 0,080 |
| Sai số chiều cao, theo loại (τ = 0 → 0,9; xe bị từ chối dùng prior chung) | 0,197 → 0,147 | 0,190 → 0,150 |
| … chỉ trên xe được dùng chiều cao theo loại, τ = 0,9 | 0,207 | 0,232 |
| Bộ phân loại CompCars cũ (yolo11s-cls-car) | 0,107 (η² 0,084) | 0,109 (η² 0,086) |

**Nguyên nhân** (xem lưới ảnh `results/20261109T054033Z_vtype_kitti/grid_val_by_pred.jpg`):
- VTID2 chụp từ trên cao, nhìn chéo 3/4, ảnh rõ.
- KITTI là camera ngang tầm, phần lớn nhìn thẳng đuôi xe, crop nhỏ và tối.
- Sai số giảm khi tăng τ chỉ vì nhiều xe hơn bị từ chối và quay về prior chung. Trên chính các xe được dùng chiều cao theo loại, sai số vẫn gấp khoảng 3 lần prior chung (0,207 và 0,232).
- Ảnh đuôi xe nhìn ngang tầm gần như không có trong VTID2. Mô hình gán phần lớn chúng vào Pickup.
- Đội xe Đức trên KITTI (hatchback, wagon) cũng không khớp phân bố lớp của VTID2.

## G.4 Khoảng cách: không qua cổng

- **Thiết lập:** V2-M với chiều cao theo loại (VT-web, VT-fit, VT-mix). Bị từ chối thì dùng prior lớp. Biến thể và τ chọn trên holdout D1. Đã tái lập V2-M: Val YOLO 0,0831.
- **Biến thể được chọn:** VT-mix, τ = 0,9. Ngay trên holdout, biến thể này cũng tệ hơn V2-M: 0,0920 so với 0,0673.

| Val, box YOLO | AbsRel | Δ so với V2-M [CI 95%] |
|---|---|---|
| V2-M | 0,0831 | — |
| VT-web | 0,1168 | +0,034 [+0,024; +0,045] |
| VT-fit | 0,0952 | +0,012 [+0,008; +0,017] |
| VT-mix (đã chọn) | 0,0949 | +0,012 [+0,008; +0,017] |

- **Cổng:** G1 không đạt; G2 không đạt (thắng 0/3 ngày LODO: D1 0,103 so với 0,100; D2 0,079 so với 0,079; D4 0,117 so với 0,089); G3 đạt (+0,003); G4 đạt (1,9 ms).
- **Kết luận: kết quả âm.** Pipeline giữ V2-M/FUc. Bộ phân loại vẫn được tích hợp sau flag `range.vehicle_type.enabled`, mặc định tắt. Trên PC tốn khoảng 10 ms/frame cho cả phân loại lẫn EKF.
- **Hướng sửa có khả năng thành công:** cần dữ liệu cùng miền, ví dụ fine-tune bằng crop KITTI hoặc dashcam có nhãn chiều cao hay nhãn loại xe. Phải khoá protocol mới trước khi chấm.

## G.5 Kalman TTC

- **Bộ lọc:** EKF trên `[ln scale, r = 1/TTC]`.
  - Chuyển trạng thái đúng cho vận tốc tương đối hằng: `r' = r/(1−rT)`.
  - Q tỉ lệ với `σ_a/Z`; cổng NIS; khởi tạo lại khi box nhảy.
  - Cảnh báo theo r có trễ: bật/tắt Warning ở 2,7/3,2 s, Critical ở 1,5/1,8 s; giữ tối thiểu 0,5 s.
- **Dữ liệu:** track D1 của E1 trên KITTI Tracking; mốc là TTC GT tới mặt gần. Chỉnh `σ_e`, `σ_a` trên 8 chuỗi dev, chấm trên 8 chuỗi eval; 0018/0019 bị loại.

**Ba lỗi metric** tìm ra khi chấm lần đầu, đều đã sửa và áp như nhau cho mọi phương pháp. Ghi trong `amendments_after_eval_opened`; output gốc được giữ lại.
1. MiD chỉ tính trên frame có `r > 0`. Mỗi bộ lọc vì thế tự bỏ frame khó của chính nó. Đã đổi sang tính trên `r` thô.
2. Sự kiện được tính là phát hiện nếu track cảnh báo bất kỳ lúc nào. Một gai nhiễu sớm 10 s vẫn được tính. Đã thêm cửa sổ thời gian quanh sự kiện GT.
3. Luật chọn tham số trên dev dùng MiD không ghép cặp, nên bị lệch do coverage.

| Eval, 8 chuỗi | Δ MiD ghép cặp so với LS-5 [CI] | Jitter SD(Δr) | Đổi mức/track (thường / có trễ) | Báo sai/giờ | Sự kiện (cửa sổ) | Trễ bật Warning |
|---|---|---|---|---|---|---|
| LS-5 (hiện tại) | — | 0,107 | 1,09 / 0,62 | 89 | 2/3 | −0,45 s |
| EKF (w + h, đã khoá) | **+13,2 [+6,1; +20,6]** | 0,061 | 0,80 / 0,49 | 74 | 2/3 | −0,40 s |
| **EKF-h (chỉ h)** | −2,9 [−6,8; +1,1] | **0,056** | **0,54 / 0,38** | **45** | 2/3 | −0,35 s |
| KF tuyến tính | +32,7 [+22,4; +44,4] | 0,046 | 0,58 / 0,40 | 60 | 2/3 | −0,30 s |
| Alpha-beta | +33,4 [+16,3; +50,6] | 0,031 | 0,42 / 0,33 | 74 | 1/3 | +0,60 s |

- **EKF đã khoá (w + h) bị loại.** Bề rộng box còn đổi theo góc yaw, nên đưa vào phép đo làm TTC lệch: sai số có dấu +20…+28 (×10⁻⁴).
- **EKF-h:**
  - độ chính xác TTC không khác LS-5 (CI chứa 0; trên dev EKF-h tốt hơn: −8,2 [−13,0; −3,3]);
  - độ giật giảm 48%, đổi mức cảnh báo giảm 39–50%, báo sai giảm một nửa;
  - trễ bật cảnh báo chỉ thêm 0,1 s.
- **Bộ lọc kiểu tuyến tính** (KF r hằng, alpha-beta) mượt hơn nhưng có bias trễ lớn; alpha-beta trễ cảnh báo +0,6 s và bỏ sót 1 sự kiện.
- **Mức bằng chứng: vừa.** EKF-h có sẵn trong danh sách ablation, nhưng được chọn sau khi mở eval. Eval chỉ có 3 sự kiện FCW. Không còn chuỗi sạch nào để xác nhận lại.

**Pipeline** (`ADAS_Pipeline_v1`, nhánh `exp/range-v7`, `scripts/25_e1f_ttc_filter.py`):
- `ttc.filter: ls5 | ekf_h | ekf`, mặc định `ls5`. Sanity: `ls5` cho cùng mức cảnh báo với E1 ở 100% dòng.
- So `ekf_h` với `ls5` trên 16 chuỗi (gồm cả chuỗi dev, nên chỉ mô tả):

  | | ls5 | ekf_h |
  |---|---:|---:|
  | MAE TTC (mặt gần) | 0,92 s | 0,55 s |
  | Precision FCW | 0,71 | 0,79 |
  | Recall FCW | 0,71 | 0,76 |
  | Báo sai/phút | 3,7 | 2,6 |
  | Đổi mức/track | 1,74 | 1,04 |
  | Coverage | 0,96 | 0,92 |

## G.6 Tái lập

```bash
python scripts/70_vtid2_audit_split.py; python scripts/71_train_vtype.py
python scripts/72_vtype_kitti.py; python scripts/73_distance_vtype.py; python scripts/74_export_vtype.py
python scripts/75_ttc_kf.py --phase dev; python scripts/75_ttc_kf.py --phase dev_all; python scripts/75_ttc_kf.py --phase eval
```

# Phụ lục H — v10: TTC theo vật với cue ảnh (OX-M điện thoại, OX-P máy tính)

## H.1 Câu hỏi và cách so

- **Câu hỏi:** đưa thông tin ảnh bên trong box vào EKF-h (v8) có làm TTC tốt hơn không, và có vượt được các phương pháp optical expansion đã công bố không?
- **Ứng viên** (đều fine-tune hoặc dùng lại model có sẵn):
  - **OX-M (điện thoại):**
    - Mạng Siamese MobileNetV4-Conv-S [25] nhận 2 crop cùng cửa sổ, ở frame t−k và t. Đầu ra là `log τ_k = log(Z_t/Z_{t−k})` và σ, học bằng loss Laplace NLL.
    - Giai đoạn 1 train trên cặp zoom tổng hợp từ KITTI Object ngày D1. 980 ảnh Object trùng dHash với chuỗi eval đã bị bỏ (`scripts/76_sf15_overlap.py`).
    - Giai đoạn 2 train trên cặp thật của 6 chuỗi dev. GT lấy từ khoảng cách mặt gần, làm mượt bậc 2 trong ±3 frame.
    - Holdout gồm 2 chuỗi 0005 và 0008, dùng để chọn checkpoint và hiệu chỉnh σ.
  - **OX-P (máy tính):**
    - TPCV [27] chạy trên cả khung hình, dùng checkpoint KITTI trong repo ScaleFlow++ [28].
    - Lấy trung vị log τ trong lõi box; σ tính từ MAD.
  - **OX-MP:** gộp cả hai cue.
- **Gộp vào EKF-h:**
  - Mỗi cue là một phép đo vô hướng `−ln(1 + k·Δt·r)`, có cổng NIS riêng (`src/dtt/ttc_multi.py`).
  - σ của cue cộng thêm một sàn sai số hệ thống, cộng kiểu tổng bình phương.
- **Benchmark:**
  - **B1:** track D1 trên KITTI Tracking; dòng dữ liệu, GT và metric giống v8.
  - **B2:** KITTI Scene Flow 2015 [29], split K-40 như các paper, chấm ở cấp vật (`obj_map`).
- **Quy trình:**
  1. Chọn trên dev và K-160.
  2. Khoá `protocols/protocol_v10_ttc.json` (commit `a2dfda8`).
  3. Chấm B1-eval và K-40, mỗi tập một lần.

## H.2 Tái lập số của paper (pixel, K-40, trước khi khoá)

| Model | MiD của nhóm | Số công bố |
|---|---|---|
| Yang & Ramanan [20], `exp-kitti-train` | **73,6** | 73,6 (README), 75 (paper) |
| Yang & Ramanan, `exp-driving` (chỉ dữ liệu tổng hợp) | 168,8 | 172,4 (README) |
| TPCV-KITTI (`cscv_kitti_42.08.pth`) | **39,3** | 42,84 (TPCV, số trích từ bảng của ScaleFlow++) |
| ScaleFlow++ Demo (model tổng quát) | 171,2 | — (số 38,44 là của bản fine-tune KITTI; không có checkpoint) |

MiD tính đúng như code eval của repo gốc:
- giữ pixel có `|log τ| < log 2`;
- cắt dự đoán ở ±log 2;
- lấy trung bình theo ảnh.

## H.3 B1-eval (8 chuỗi, protocol đã khoá)

Nguồn: `results/20261110T134550Z_ttc_v10_eval/ttc_v10_eval.json`.

| Phương pháp | MiD | Δ so với EKF-h [CI theo track] | MiD bin 0–3 s | Jitter | Báo sai/giờ | Sự kiện |
|---|---:|---|---:|---:|---:|---|
| P0 box-ratio (1 cặp) | 156,8 | +46,3 [+38,2; +54,6] | — | 0,248 | 253 | 3/3 |
| LS-5 | 119,4 | (EKF-h − LS-5 = −2,9) | 157,7 | 0,107 | 89 | 2/3 |
| **EKF-h (v8)** | 94,7 | — | 139,8 | 0,056 | 45 | 2/3 |
| OX-M (s17, triển khai) | 89,6 | −1,8 [−9,2; +5,6] | 118,8 | 0,074 | 104 | 2/3 |
| OX-M s29 / s41 | 87,2 / 88,6 | −3,4 / −0,5 (CI đều chứa 0) | 111,5 / 118,2 | 0,077 / 0,075 | 119 / 89 | 2/3 |
| OX-P | 80,6 | −6,9 [−16,2; +1,9] | 100,0 | 0,057 | 15 | 2/3 |
| OX-MP | 75,3 | **−12,7 [−20,8; −4,7]** | 96,7 | 0,065 | 104 | 2/3 |
| *TPCV thô (1 cặp, không lọc)* | *70,3* | ***−27,0 [−39,1; −15,6]*** | *77,1* | *0,076* | *15* | *2/3* |

| Cổng (protocol v10) | G1: CI < 0 | G2: bin 0–3 s | G3: báo sai/giờ | G4: độ trễ | G5: int8 | Kết luận |
|---|---|---|---|---|---|---|
| OX-M | ✗ | ✓ | ✗ (104 so với 45) | ✓ (int8 2,6 ms/cặp, 1 thread) | ✓ (+1,4) | **không nhận** |
| OX-P | ✗ (CI tới +1,9) | ✓ | ✓ | ✗ (khoảng 190 ms/khung trên GPU khi chạy chung GPU với việc khác; cần ≤ 30) | — | **không nhận** |
| OX-MP | ✓ | ✓ | ✗ | ✗ | — | **không nhận** |

**Đọc kết quả:**
- **OX-M không chuyển được từ dev sang eval:**
  - Trên dev, MiD của OX-M là 58,7, EKF-h là 93,5. Nhưng 6/8 chuỗi dev nằm trong dữ liệu train giai đoạn 2, nên số dev lạc quan.
  - Cue thô 1 cặp: 142,5 trên eval so với 94,4 trên dev.
  - Ba seed cho số như nhau (87–90). Vậy khoảng cách đến từ việc có ít dữ liệu thật (6 chuỗi), không phải do seed.
- **Báo sai tăng khi thêm cue ảnh** (104/giờ so với 45/giờ). Tập eval chỉ dài 0,067 giờ: 104/giờ nghĩa là khoảng 7 sự kiện báo sai so với 3, nên con số này dao động rất mạnh.
- **Phát hiện post-hoc, chỉ để mô tả, không phải ứng viên đã khoá:**
  - Dùng TPCV thô (1 cặp, không qua EKF) lại cho kết quả tốt nhất: MiD 70,3, Δ −27,0, báo sai 15/giờ.
  - Gộp qua EKF làm TPCV kém đi, vì σ chọn trên dev đặt quá nhiều trọng số cho box.
  - Hướng tiếp theo: cue dense làm phép đo chính, box chỉ dùng để khởi tạo. Cần protocol và dữ liệu mới để kiểm.
- **Độ nhạy với rò rỉ:**
  - Checkpoint TPCV-KITTI đã thấy 18 cảnh SF15 trùng với chuỗi eval.
  - Bỏ 2.416 frame nằm trong ±10 frame quanh các frame trùng:
    - TPCV thô: −30,4 [−45,5; −17,1];
    - OX-MP: −13,4 [−23,8; −3,0];
    - OX-P: −9,7 [−20,8; +0,9].
  - Kết luận không đổi chiều.

## H.4 B2: K-40 cấp vật (86 vật, 40 cảnh)

Nguồn: `results/20261110T134641Z_sf15_object_k40/sf15_object.json`.
- GT của mỗi vật là trung vị log(d0/d1) trên vật đó.
- Các model dense được dùng mask oracle, hoặc lõi box.
- OX-M được dùng box ở frame 11, tạo bằng cách warp mask theo GT flow (tức là một tracker oracle).

| Phương pháp | Dữ liệu train | MiD (mask / box) | Trung vị | RTE |
|---|---|---|---|---|
| TPCV-KITTI | Things + KITTI K-160 | **59,4** / 71,5 | 46,0 | 9,8% |
| Yang & Ramanan `exp-kitti-train` | Driving + K-160 | 82,0 / 98,4 | 56,8 | 16,5% |
| **OX-M** (3 seed) | KITTI Object D1 + Tracking dev | 124,9 / 122,4 / 123,6 | 63,7–74,0 | 14–17% |
| ScaleFlow++ Demo | tổng quát | 224,6 / 230,2 | 151,2 | 44% |
| Yang & Ramanan `exp-driving` | chỉ dữ liệu tổng hợp | 334,0 / 319,4 | 245,1 | 67% |

Δ ghép cặp của OX-M (s17), bootstrap theo cảnh:

| So với | Δ MiD [CI] |
|---|---|
| TPCV (box) | +53,4 [+29,1; +78,4] |
| `exp-kitti-train` (box) | +26,6 [+4,3; +49,2] |
| ScaleFlow++ Demo | −105,3 [−177,3; −44,3] |
| `exp-driving` | −194,5 [−263,5; −139,5] |

**Đọc kết quả:**
- **OX-M tốt hơn rõ các model không train trên KITTI**, dù chỉ dùng crop 128 px, chạy 2,6 ms/cặp trên CPU và nặng 1,4 MB.
- **OX-M kém các model đã fine-tune trên K-160.** Các model này học trên chính miền SF15, còn OX-M chưa từng thấy SF15.
- **Kết luận "hơn paper": không đạt** trên benchmark của paper.

## H.5 Điện thoại

Nguồn: `results/20261110T123018Z_ttcnet_export/oxm_meta.json` (fp32, int8 chỉ backbone) và `results/20261110T122539Z_ttcnet_export/oxm_meta.json` (int8 tất cả op).

| | fp32 | int8 (chỉ backbone) | int8 (tất cả op) |
|---|---|---|---|
| Kích thước | 2,18 MB | 1,37 MB | 0,67 MB |
| ms/cặp (CPU PC, 1 thread) | 3,1 | 2,6 | 2,2 |
| MiD holdout | 126,1 | 127,5 | 149,1 (trượt G5) |

- Lượng tử cả phần fusion (nhân feature đã chuẩn hoá) làm mất độ chính xác. Giữ fusion và head ở fp32 thì đạt cổng G5.
- Chưa đo độ trễ trên A73 và Tab S9 FE.

## H.6 Ablation, kết quả âm, sai lệch so với plan

| Thay đổi | MiD holdout (dev) |
|---|---:|
| MobileNetV4-S, 2 giai đoạn (chọn) | 126,1 |
| EfficientNet-Lite0, 2 giai đoạn | 140,7 |
| MobileNetV4-S, chỉ giai đoạn 2 (không có cặp tổng hợp) | 185,9 |
| Box-ratio trên cùng box nhiễu | 408,5 |

**Kết quả âm:**
- Cue dense chỉ train trên dữ liệu tổng hợp (`exp-driving`) làm EKF xấu đi: MiD thô 133,6 trên eval; trên dev, gộp vào EKF cho 140–141 so với 93,5 của EKF-h (lần chạy dev đầu, `results/20261110T110947Z_ttc_v10_dev`). Không cấu hình nào qua luật chọn trên dev.
- OX-M bản đầu bị tràn fp16 ở phép nhân feature, làm BatchNorm ra NaN. Đã sửa bằng cách chuẩn hoá feature và chạy fusion ở fp32 (commit `0531cee`).

**Sai lệch so với plan** (đã ghi trong protocol):
- OX-P không fine-tune lại. Checkpoint ScaleFlow++ Demo là model tổng quát (MiD 171), còn bản đã fine-tune thì đã thấy K-160. Rủi ro rò rỉ được xử lý bằng phân tích độ nhạy ở H.3.
- Không dùng VTID2 trong giai đoạn 1.
- Lưới sàn σ được thêm sau lần chạy dev đầu tiên.

**Mức bằng chứng:**
- B1: Moderate, vì tập eval đã dùng ở v8 và chỉ có 3 sự kiện.
- K-40: Moderate–Strong, vì tập sạch, 86 vật, CI tính theo cảnh.

## H.7 Tái lập

```bash
python scripts/76_sf15_overlap.py
python scripts/77_train_ttcnet.py --backbone mobilenetv4_conv_small.e2400_r224_in1k --seed 17   # + 29, 41, --no-stage1
python scripts/83_ttcnet_predict.py --run outputs/<run>; python scripts/82_export_ttcnet.py --run outputs/<run>
# .venv_ttc (repo gốc trong D:/adas_work/third_party):
python scripts/79_cache_expansion.py --model p3_kitti|p3_driving|p4_demo|p5_tpcv_kitti --target sf15|tracking
python scripts/80_ttc_v10.py --phase dev --cue oxm=... --cue tpcv=...; python scripts/81_sf15_object.py --split k160 ...
python scripts/80_ttc_v10.py --phase eval; python scripts/81_sf15_object.py --split k40
```


# Phụ lục J — v12: bậc thang cải tiến depth và TTC, test chéo KITTI → nuScenes, so với paper

## J.0 Câu hỏi và cách làm

- **Câu hỏi:** bắt đầu từ phương pháp geometric gốc (depth = tam giác đồng dạng `Z = f·H/h`; TTC = tỉ lệ chiều cao box giữa 2 frame), mỗi bước cải tiến có làm sai số giảm thật (**accuracy**) hay chỉ khớp lại dữ liệu đã dùng để chỉnh (**repetition**)?
- **Bậc thang** (mỗi bậc chỉ đổi 1 thứ): depth D0→D5 (nhánh toán) và L1, L2 (head nhẹ ≤ 3 ms); TTC T0→T4 (nhánh toán) và OX-M (model).
- **Chọn tham số chỉ trên KITTI**, khoá `protocols/protocol_v12.json` (commit `511941b`), rồi mở nuScenes val **một lần** (`TEST_OPENED_v12_nuscenes.json`, commit `027dbe9`); amendment A1 (`82ab6f4`) chỉ sửa loader cho 2 bộ intrinsics camera, trước khi có số nào. Trên nuScenes chỉ tự hiệu chỉnh không nhãn.
- **Luật nhãn** (so với bậc liền trước): **accuracy** = KITTI tốt hơn có ý nghĩa VÀ CI95 của Δ trên nuScenes < 0; **không kém** = KITTI tốt hơn, nuScenes chỉ đạt cận trên < +0.005 AbsRel / +5 MiD; **repetition** = KITTI tốt hơn nhưng nuScenes vượt biên; **không có lợi trên KITTI** = loại từ đầu.
- **Kết quả nhãn:** depth — L1−D2 và L2−D4 là accuracy; D2, D4, D5 không kém; D1, D3 không có lợi trên KITTI. TTC — T1−T0, T2−T1, T3−T2 là accuracy; T4 không kém; OX-M là repetition (bị loại). Bảng đầy đủ: `results/v12/compare.md`.
- Các bảng dưới chỉ giữ **bậc gốc + bậc accuracy** của mỗi module, đặt cạnh số paper (ghi tên tác giả). In đậm = tốt nhất cả cột.

**Module chọn:** depth = **L2-int8** — tốt nhất ở điều kiện triển khai (box YOLO, GT mặt gần) trên cả KITTI lẫn nuScenes (Bảng J.3) và với box YOLO trên nuScenes theo protocol paper (Bảng J.2, L2 fp32). **L1** tốt nhất khi chấm bằng box GT (J.1, J.2) và trên KITTI theo GT LiDAR p10 kể cả box YOLO (J.1) → thứ hạng L1/L2 phụ thuộc định nghĩa GT và loại box. Riêng Pedestrian trên nuScenes, D0 gốc tốt nhất (J.2b). TTC = **T3** (EKF-h + scale KLT), tốt nhất ở mọi cột sai số (J.4).

## Bảng J.1. Depth trên KITTI 3DOP val — protocol của paper (box GT, GT = LiDAR p10 kiểu DistFormer)

| Phương pháp | AbsRel All ↓ (box GT) | AbsRel Car ↓ | RMSE Car (m) ↓ | δ1 Car ↑ | AbsRel All ↓ (box YOLO) | ms/object ↓ |
|---|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.1277 [0.1219; 0.1352] | 0.1328 [0.1254; 0.1428] | 3.19 | 0.878 | 0.1520 [0.1437; 0.1635] | **0.007** |
| L1 — head dư FUc+R | **0.0816** [0.0795; 0.0837] | **0.0787** [0.0766; 0.0811] | 2.38 | **0.949** | **0.0978** [0.0948; 0.1009] | 0.783 |
| L2 — head bất biến camera (fp32) | 0.1115 [0.1086; 0.1150] | 0.1108 [0.1073; 0.1152] | 2.67 | 0.870 | 0.1154 [0.1125; 0.1187] | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1130 [0.1100; 0.1165] | 0.1116 [0.1082; 0.1160] | 2.74 | 0.871 | 0.1175 [0.1146; 0.1208] | 0.802 |
| SVR — Gökçe et al. (2015) | 1.4720 | – | – | – | – | – |
| IPM — Tuohy et al. (2010) | 0.3900 | – | – | – | – | – |
| DisNet — Haseeb et al. (2018) | 0.2530 | 0.2649 | 6.17 | 0.702 | – | – |
| Zhu & Fang (2019) | 0.5410 | 0.1610 | 3.58 | 0.848 | – | – |
| Depth Anything V2-L — Yang et al. (2024) | 0.2722 | – | – | – | – | – |
| DistFormer — Panariello et al. (2025) | 0.1039 | 0.0997 | **2.11** | 0.943 | – | – |

Mình: 6 lớp có prior, n = 19723 object (box GT), 14160 Car. Paper: số trong DistFormer Table 3/C (DisNet, Zhu & Fang do DistFormer chạy lại; Depth Anything V2 dùng trọng số metric gốc). Hàng 'All' của paper gồm mọi lớp khác DontCare. KITTI val đã mở nhiều lần ở v6–v11 nên cột này là mô tả, không phải test sạch.

## Bảng J.2. Depth trên nuScenes val — protocol của paper (box GT, GT = Z tâm box 3D)

| Phương pháp | AbsRel ↓ (box GT) | RMSE (m) ↓ | δ1 ↑ | AbsRel ↓ (box YOLO) | ms/object ↓ |
|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.1293 [0.1090; 0.1501] | 6.739 | 0.806 | 0.1193 [0.1048; 0.1329] | **0.007** |
| L1 — head dư FUc+R | 0.1079 [0.0951; 0.1239] | 5.842 | 0.871 | 0.1049 [0.0932; 0.1180] | 0.783 |
| L2 — head bất biến camera (fp32) | 0.1293 [0.1137; 0.1448] | 6.256 | 0.800 | **0.1006** [0.0902; 0.1130] | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1265 [0.1120; 0.1420] | 6.121 | 0.804 | 0.1026 [0.0930; 0.1141] | 0.802 |
| SVR — Gökçe et al. (2015) † | 0.5765 | 19.180 | 0.325 | – | – |
| DisNet — Haseeb et al. (2018) † | 0.1847 | 8.270 | 0.766 | – | – |
| Zhu & Fang (2019) † | 0.1495 | 7.507 | 0.845 | – | – |
| DistFormer — Panariello et al. (2025) (no MoM) † | 0.1116 | 6.363 | 0.911 | – | – |
| DistFormer — Panariello et al. (2025) (+MoM) † | **0.0813** | **5.092** | **0.953** | – | – |

† Train trên nuScenes (val chính thức đầy đủ). Mình **zero-shot** (chỉ train KITTI) trên 23 scene val của blob 01, Car/Pedestrian/Cyclist có điểm LiDAR trong box, n = 4345 object (box GT). Dự đoán của mình = mặt gần + ½ chiều dài prior của lớp (prior fit trên KITTI train). → Không cùng điều kiện; in đậm chỉ để đọc nhanh, không phải tuyên bố thắng.

## Bảng J.2b. nuScenes, chỉ Pedestrian, so với mốc zero-shot của paper

| Phương pháp | AbsRel ↓ (box GT) | AbsRel ↓ (box YOLO) |
|---|---|---|
| D0 — tam giác đồng dạng (gốc) | **0.0662** [0.0541; 0.0801] | **0.0794** [0.0691; 0.0933] |
| L1 — head dư FUc+R | 0.0965 [0.0818; 0.1160] | 0.0983 [0.0789; 0.1238] |
| L2 — head bất biến camera (fp32) | 0.1040 [0.0860; 0.1216] | 0.0812 [0.0694; 0.0960] |
| **L2-int8 — module chọn (điện thoại)** | 0.0996 [0.0870; 0.1143] | 0.0867 [0.0747; 0.0999] |
| DistFormer — Panariello et al. (2025) — MOTSynth → nuScenes | 0.1994 | – |

Mình: KITTI → nuScenes, n = 1717 Pedestrian (box GT). Paper: train dữ liệu tổng hợp MOTSynth → nuScenes (DistFormer Table 5). Cùng kiểu zero-shot nhưng tập object khác → chỉ tham khảo.

## Bảng J.3. Depth ở điều kiện triển khai (box YOLOv8s D1, GT = mặt gần) — không có số paper

| Phương pháp | KITTI val AbsRel ↓ | nuScenes val AbsRel ↓ | nuScenes RMSE (m) ↓ | nuScenes δ1 ↑ | ms/object ↓ |
|---|---|---|---|---|---|
| D0 — tam giác đồng dạng (gốc) | 0.2213 [0.2019; 0.2480] | 0.1389 [0.1151; 0.1651] | 6.017 | 0.838 | **0.007** |
| L1 — head dư FUc+R | 0.1379 [0.1316; 0.1451] | 0.1210 [0.1036; 0.1366] | **5.176** | 0.883 | 0.783 |
| L2 — head bất biến camera (fp32) | **0.0964** [0.0938; 0.0992] | **0.1031** [0.0938; 0.1143] | 5.395 | **0.884** | 1.397 |
| **L2-int8 — module chọn (điện thoại)** | 0.1006 [0.0979; 0.1033] | 0.1058 [0.0972; 0.1162] | 5.426 | 0.870 | 0.802 |

Δ nuScenes (bậc − bậc liền trước) và nhãn: L1-D2: -0.0202 [-0.0366; -0.0076] (accuracy); L2-D4: -0.0321 [-0.0460; -0.0174] (accuracy). KITTI val ở đây là mô tả (đã mở nhiều lần).

## Bảng J.4. TTC theo object — bậc gốc + các bậc accuracy (MiD ×1e4)

| Phương pháp | nuScenes MiD ↓ | nuScenes RTE trung vị (%) ↓ | KITTI B1-eval MiD ↓ | KITTI B1-eval RTE trung vị (%) ↓ | Báo động sai/giờ (B1) ↓ | ms/object ↓ |
|---|---|---|---|---|---|---|
| T0 — tỉ lệ box 2 frame (gốc) | 246.1 [208.3; 300.4] | 47.2 | 156.8 [140.7; 174.8] | 36.8 | 253.1 | **0.0004** |
| T1 — LS5 | 96.3 [85.8; 109.2] | 24.8 | 119.4 [101.0; 142.3] | 22.2 | 89.3 | 0.0110 |
| T2 — EKF-h | 73.2 [61.2; 85.0] | 18.7 | 94.7 [83.9; 107.8] | 18.9 | **44.7** | 0.0103 |
| **T3 — EKF-h + scale KLT (module chọn)** | **57.4** [50.2; 64.5] | **14.9** | **77.0** [67.6; 87.7] | **16.0** | **44.7** | 1.9537 |

nuScenes: 23 scene val, track D1 + ByteTrack, GT TTC từ chú thích 3D tại keyframe; KITTI B1-eval: 8 chuỗi Tracking (mô tả). ms/object: bước filter (`scripts/123`, Python 1 luồng); T3 = filter + KLT (1.936 ms, run khoá). Δ nuScenes: T1-T0 -106.0 [-131.5; -84.9]; T2-T1 -17.1 [-23.6; -10.6]; T3-T2 -15.2 [-22.4; -8.4] — cả 3 nhãn accuracy. Không paper nào báo TTC trên nuScenes hay KITTI Tracking → bảng này chỉ so nội bộ.

## Bảng J.5. TTC của paper (tham khảo, KHÔNG cùng tập/metric với Bảng J.4)

| Phương pháp (paper) | MiD ×1e4 ↓ | Tập / mức |
|---|---|---|
| Optical expansion — Yang & Ramanan (2020) | 75.00 | KITTI K-40, pixel |
| TPCV — Ling et al. (2023) | 42.84 | KITTI K-40, pixel |
| ScaleFlow++ — Ling & Sun (2024) | 38.44 | KITTI K-40, pixel |
| Deep Scale — Shi et al. (2023) | 14.40 | TSTTC val, box |

K-40 chấm MiD trên từng pixel (dense optical expansion), còn module của mình chấm trên từng object qua track → khác metric, không in đậm và không xếp hạng chung. TSTTC (Deep Scale) chấm cấp box, gần nhất với cách của mình, nhưng dataset chưa tải nên chưa chạy được.

## J.6 Hạn chế

- nuScenes chỉ có 23 scene val (blob 01) → CI rộng; tập này đã dùng hết sau 1 lần mở. Bộ lọc (z_near > 0.5 m, có ≥ 1 điểm LiDAR trong box, 5 lớp) giữ 5082/9029 object chiếu vào ảnh (`nusc_depth.population` trong `locked_results.json`) nên tập chấm nghiêng về object gần, nhiều điểm LiDAR.
- So paper trên nuScenes không cùng điều kiện (paper train trên nuScenes, mình zero-shot từ KITTI); KITTI val là cột mô tả vì đã mở nhiều lần.
- TTC không có paper nào báo trên nuScenes/KITTI Tracking ở mức object; số K-40 của paper là mức pixel. TSTTC (cùng mức box) chưa tải.
- ms/object đo trên CPU desktop 1 luồng, chưa đo trên điện thoại.

## J.7 Tái lập

```bash
python scripts/120_v12_locked_eval.py   # run khoá, outputs/20261114T054728Z_v12_locked
python scripts/121_v12_tables.py --results outputs/20261114T054728Z_v12_locked/results.json
python scripts/123_v12_ttc_filter_latency.py
python scripts/124_v12_best_vs_paper.py
```


# Phụ lục K — v13: model TTC OX-S và tập ngoài thứ 3 (Argoverse 2)

## K.0 Câu hỏi và cách làm

- **Câu hỏi:** (1) ở TTC, model học (thay OX-M bị nhãn repetition ở v12) có hơn phương pháp toán không; (2) các nhãn accuracy /
  repetition của bậc thang v12 có giữ trên một tập thứ 3 (camera dọc 1550×2048, 20 Hz, méo xuyên tâm, thành phố Mỹ) không.
- **OX-S:** encoder MobileNetV4-Conv-S (stride 8, chiếu 32 kênh) cho 2 crop; feature crop frame trước được lấy mẫu ở 16 mức scale
  (log τ ∈ [−0,4; 0,2]) × 3×3 dịch, tương quan cosine với crop frame sau, phân loại bin (nhãn mềm) + Laplace NLL (ý tưởng Deep Scale,
  Shi et al. 2023). Lấy mẫu bằng 2 MatMul tách trục (trùng `grid_sample`). Kích thước chọn theo ngân sách ≤ 3 ms/vật: bản đầy đủ
  (64 kênh, 31 bin) 8,0 ms/cặp nên bị loại; 2 bản nhẹ train song song, chọn trên dev.
- **Train:** cặp zoom tổng hợp (KITTI Object) → cặp thật KITTI Tracking dev + nuScenes train; augment màu, mờ, giảm phân giải, JPEG.
  **Dev:** KITTI holdout + nuScenes val (đã mở ở v12 → chỉ còn là dev). Chọn seed và σ của cue bằng MiD của T-M theo track trên dev.
- **Khoá:** `protocols/protocol_v13.json` (commit `c35fda8`) → mở Argoverse 2 (`TEST_OPENED_v13_av2.json`, `24c0432`) → kết quả.
  25 log val chọn ngẫu nhiên (seed 17); GT từ cuboid chú thích (không tải LiDAR); detector + lane cache trước khi khoá.
- **Luật nhận T-M (khoá trước):** cận trên CI95 của Δ MiD (T-M − T2) < 0 trên Argoverse 2.

## Bảng K.1. TTC theo object, MiD ×1e4 (thấp hơn tốt hơn), track D1 + ByteTrack, lớp chính

| Phương pháp | Argoverse 2 (v13, mở 1 lần) | nuScenes val (v12) | KITTI B1-eval (v12, mô tả) | AV2 RTE trung vị % | AV2 coverage |
|---|---|---|---|---|---|
| T0 tỉ lệ box 2 frame | 231.5 [210.1; 260.9] | 246.1 [208.3; 300.4] | 156.8 [140.7; 174.8] | 60.5 | 0.984 |
| T1 LS5 | 153.2 [129.0; 184.9] | 96.3 [85.8; 109.2] | 119.4 [101.0; 142.3] | 36.3 | 0.944 |
| T2 EKF-h | 73.6 [64.3; 84.9] | 73.2 [61.2; 85.0] | 94.7 [83.9; 107.8] | 19.1 | 0.939 |
| T3 EKF-h + KLT (math) | **59.3 [52.0; 68.2]** | **57.4 [50.2; 64.5]** | **77.0 [67.6; 87.7]** | 15.9 | 0.938 |
| T4 Hybrid + depth | 74.0 [64.1; 86.4] | 74.5 [61.2; 87.4] | 94.3 [83.3; 106.9] | 19.0 | 0.939 |
| OX-M (model v10) | 64.3 [57.1; 72.5] | 96.2 [86.6; 105.2] | 89.6 [79.0; 101.2] | 17.3 | 0.932 |
| T-M EKF-h + OX-S (model v13) | 70.5 [62.4; 79.9] | – | – | 18.4 | 0.938 |

T-M trên nuScenes = số dev khi chọn tham số (nuScenes val đã mở ở v12, dùng làm dev ở v13) → không phải test sạch. T-M không có số KITTI B1-eval (không chạy ở v13).

## Bảng K.2. So sánh cặp trên Argoverse 2 (Δ = mới − cũ, CI95)

| So sánh | Δ AV2 | Nhãn AV2 | Nhãn v12 (KITTI→nuScenes) |
|---|---|---|---|
| T-M-T2 | -2.3 [-4.3; -0.8] | accuracy | – |
| T-M-T3 | +10.0 [+8.0; +11.9] | mô tả | – |
| T-M-OX-M | +3.8 [+1.3; +6.2] | mô tả | – |
| T1-T0 | -63.8 [-76.2; -49.1] | accuracy | accuracy |
| T2-T1 | -42.5 [-47.6; -37.2] | accuracy | accuracy |
| T3-T2 | -12.1 [-15.1; -9.6] | accuracy | accuracy |
| T4-T2 | +0.3 [-0.3; +1.0] | non-inferior | non-inferior |
| OX-M-T2 | -5.7 [-9.2; -2.2] | accuracy | repetition |
| D1-D0 | -0.0022 [-0.0063; +0.0022] | non-inferior | no KITTI gain |
| D2-D1 | -0.0059 [-0.0123; -0.0003] | accuracy | non-inferior |
| D3-D2 | +0.0004 [-0.0004; +0.0013] | non-inferior | no KITTI gain |
| D4-D2 | +0.0003 [-0.0012; +0.0018] | non-inferior | non-inferior |
| L1-D2 | -0.0130 [-0.0182; -0.0077] | accuracy | accuracy |
| L2-D4 | -0.0102 [-0.0162; -0.0042] | accuracy | accuracy |
| L2-L1 | +0.0031 [-0.0045; +0.0095] | mô tả | no KITTI gain |

Luật nhận T-M (khoá trước): T-M is ADOPTED as the pipeline 'model' TTC iff the AV2 cluster-bootstrap CI95 of MiD(T-M) - MiD(T2) (primary classes, D1 boxes) has upper bound < 0 ('accuracy'); upper bound < +5 MiD = 'non-inferior' (kept but not recommended over T3); otherwise negative result. No change after opening.

## Bảng K.3. Depth, AbsRel (lớp chính)

| Bậc | AV2 box YOLO, mặt gần | AV2 box GT, mặt gần | AV2 box YOLO, tâm box | nuScenes v12, box YOLO, mặt gần |
|---|---|---|---|---|
| D0 tam giác đồng dạng | 0.1271 [0.1172; 0.1370] | 0.1315 [0.1210; 0.1427] | 0.1229 [0.1124; 0.1333] | 0.1389 [0.1151; 0.1651] |
| D1 prior mặt gần | 0.1249 [0.1128; 0.1378] | 0.1244 [0.1153; 0.1341] | 0.1195 [0.1075; 0.1325] | 0.1428 [0.1198; 0.1683] |
| D2 + cue tiếp đất | 0.1190 [0.1091; 0.1295] | 0.1204 [0.1111; 0.1303] | 0.1151 [0.1048; 0.1260] | 0.1412 [0.1154; 0.1694] |
| D3 horizon từ lane | 0.1195 [0.1091; 0.1300] | 0.1205 [0.1110; 0.1302] | 0.1154 [0.1048; 0.1263] | 0.1415 [0.1176; 0.1690] |
| D4 box cắt mép | 0.1193 [0.1090; 0.1300] | 0.1214 [0.1117; 0.1316] | 0.1156 [0.1052; 0.1268] | 0.1352 [0.1162; 0.1509] |
| L1 head dư v11 | **0.1060 [0.0957; 0.1161]** | **0.1184 [0.1086; 0.1284]** | **0.1001 [0.0899; 0.1102]** | 0.1210 [0.1036; 0.1366] |
| L2 head bất biến camera | 0.1091 [0.0978; 0.1201] | 0.1270 [0.1138; 0.1404] | 0.1081 [0.0963; 0.1196] | **0.1031 [0.0938; 0.1143]** |
| L2-int8 (model, phone) | 0.1097 [0.0989; 0.1204] | 0.1247 [0.1119; 0.1374] | 0.1083 [0.0968; 0.1195] | 0.1058 [0.0972; 0.1162] |

D5 (Kalman theo track) trên box track khớp GT, n = 24925: D4 0.1181 → D5 0.1149, Δ -0.0033 [-0.0079; +0.0012].

Quần thể AV2: 67098 object (62188 lớp chính) trong 25 log; khớp box YOLO 28954.

## Bảng K.4. OX-S (model TTC v13)

| Mục | Giá trị |
|---|---|
| Backbone | mobilenetv4_conv_small.e2400_r224_in1k (stride 8), 16 bin log τ ∈ [-0.4, 0.2], crop 64/96 px |
| Kích thước ONNX | fp32 0.30 MB, int8 0.19 MB |
| Latency CPU 1 luồng / cặp | fp32 1.31 ms, int8 1.27 ms (median) |
| KITTI holdout MiD cặp | torch 196.2, int8 196.5, tỉ lệ box 331.7 |
| Tham số cue (chọn trên dev) | sigma_scale 0.5, sigma_floor 0.02, seed run `outputs/20261120T173015Z_oxs_32-1-16_s41` |

## K.5 Kết luận

- **TTC:** T-M **đạt luật** (Δ so với EKF-h −2,3 [−4,3; −0,8]) nên được giữ làm chế độ `model`, nhưng **kém T3** (EKF-h + KLT) +10,0
  [+8,0; +11,9] và kém cả OX-M trên Argoverse 2. T3 tốt nhất trên cả 3 tập (KITTI B1-eval, nuScenes, Argoverse 2) → với TTC, phương
  pháp toán vẫn thắng model nhẹ. OX-M: repetition trên nuScenes nhưng accuracy trên Argoverse 2 → kết luận về model TTC phụ thuộc tập.
- **Khoảng cách:** L1 − D2 và L2 − D4 giữ nhãn accuracy trên Argoverse 2 → cải tiến bằng head nhẹ là thật; D4 và D5 chỉ "không kém".
- **Hạn chế:** GT Argoverse 2 lấy từ cuboid (không có df_exact LiDAR); quần thể nhiều vật xa (trung vị z_near ≈ 59 m); 25 log → CI
  rộng; latency đo trên CPU desktop.

## K.6 Tái lập

```bash
python scripts/133_v13_av2_download.py && python scripts/134_v13_av2_gt.py
python scripts/101_v12_nusc_cache.py --slim <gt>/slim_meta.json --splits val --splits-file <gt>/splits.json --root <av2 val>
python scripts/131_train_oxs.py --arch 32,1,16 --seed 17|29|41 ; python scripts/135_v13_eval.py --mode dev --oxs-runs ...
python scripts/132_export_oxs.py --run <seed 41> ; python scripts/137_v13_write_protocol.py ... ; python scripts/135_v13_eval.py --mode locked
python scripts/138_v13_tables.py --locked <run>/results.json --export <export>
```


# Tài liệu tham khảo

Thông tin xuất bản kiểm ngày 2026-11-06 qua Crossref (siêu dữ liệu do nhà xuất bản đăng ký) hoặc trang chính thức. Mục nào chưa kiểm được thì ghi rõ.

1. Badki A., Gallo O., Kautz J., Sen P. *Binary TTC: A Temporal Geofence for Autonomous Navigation.* CVPR 2021, pp. 12941–12950. doi:10.1109/CVPR46437.2021.01275
2. Cameron A. C., Miller D. L. *A Practitioner's Guide to Cluster-Robust Inference.* Journal of Human Resources 50(2), 2015, pp. 317–372. (Chưa đối chiếu Crossref.)
3. Chen X., Kundu K., Zhu Y., Berneshawi A., Ma H., Fidler S., Urtasun R. *3D Object Proposals for Accurate Object Class Detection.* NeurIPS 28, 2015. Nguồn của split train/val nửa-nửa; số 3.712/3.769 trong khoá luận là của file danh sách ảnh (repo frustum-pointnets), không phải con số ghi trong paper.
4. Dagan E., Mano O., Stein G. P., Shashua A. *Forward collision warning with a single camera.* IEEE Intelligent Vehicles Symposium 2004, pp. 37–42. doi:10.1109/IVS.2004.1336352
5. Dubská M., Herout A., Sochor J. *Automatic Camera Calibration for Traffic Understanding.* BMVC 2014, pp. 42.1–42.12. doi:10.5244/C.28.42
6. Dwork C., Feldman V., Hardt M., Pitassi T., Reingold O., Roth A. *The reusable holdout: Preserving validity in adaptive data analysis.* Science 349(6248), 2015, pp. 636–638. doi:10.1126/science.aaa9375
7. Euro NCAP. *Crash Avoidance Frontal Collisions Protocol*, Version 1.2 (July 2026, implementation January 2026). cdn.euroncap.com
8. Geiger A., Lenz P., Urtasun R. *Are we ready for autonomous driving? The KITTI vision benchmark suite.* CVPR 2012, pp. 3354–3361. doi:10.1109/CVPR.2012.6248074
9. Geiger A., Lenz P., Stiller C., Urtasun R. *Vision meets robotics: The KITTI dataset.* IJRR 32(11), 2013, pp. 1231–1237. doi:10.1177/0278364913491297
10. Haseeb M. A., Guan J., Ristić-Đurrant D., Gräser A. *DisNet: A novel method for distance estimation from monocular camera.* PPNIV'18 (workshop của IROS 2018; venue lấy theo trang workshop, PDF không ghi). project.inria.fr/ppniv18/files/2018/10/paper22.pdf
    - Paper **không báo AbsRel** trên dữ liệu của mình (chỉ có các phép đo thực địa rời rạc).
    - Số 0,253 cho DisNet trên KITTI là của bảng trong [12].
11. Lu Y., Ma X., Yang L., Zhang T., Liu Y., Chu Q., Yan J., Ouyang W. *Geometry Uncertainty Projection Network for Monocular 3D Object Detection* (GUPNet). ICCV 2021, pp. 3091–3101. doi:10.1109/ICCV48922.2021.00310
12. Panariello A., Mancusi G., Haj Ali F., Porrello A., Calderara S., Cucchiara R. *Monocular per-object distance estimation with Masked Object Modeling* (DistFormer). Computer Vision and Image Understanding 253, 2025, 104303. doi:10.1016/j.cviu.2025.104303
13. Qin Z., Li X. *MonoGround: Detecting Monocular 3D Objects from the Ground.* CVPR 2022, pp. 3783–3792. doi:10.1109/CVPR52688.2022.00377
14. Shi X., Ye Q., Chen X., Chen C., Chen Z., Kim T.-K. *Geometry-based Distance Decomposition for Monocular 3D Object Detection* (thường gọi là MonoRCNN). ICCV 2021, pp. 15152–15161. doi:10.1109/ICCV48922.2021.01489
15. Song S., Chandraker M. *Robust Scale Estimation in Real-Time Monocular SFM for Autonomous Driving.* CVPR 2014, pp. 1566–1573. doi:10.1109/CVPR.2014.203
16. Stein G. P., Mano O., Shashua A. *Vision-based ACC with a single camera: bounds on range and range rate accuracy.* IEEE Intelligent Vehicles Symposium 2003, pp. 120–125. doi:10.1109/IVS.2003.1212895
17. Tomas M. C. A., Oropilla J. D. E., Senga E. N. P., Tandoc D. A. *Distance Estimation of Vehicles using Triangle Similarity and Feature Extraction.* CIIS 2023 (ACM), pp. 39–45. doi:10.1145/3638209.3638216
18. U.S. NHTSA. *Forward Collision Warning System Confirmation Test* (NCAP test procedure, February 2013, docket NHTSA-2006-26555). Tiêu đề và ngày lấy theo báo cáo thử nghiệm OCAS-DRI-FCW-13-016 có trích dẫn tài liệu này; bản gốc chưa mở được. Ngưỡng 2,1 / 2,4 / 2,0 s lấy từ báo cáo đó (nrd-static.nhtsa.dot.gov/reports/vehdb/v00000/v08900/v08974R001.pdf).
19. Yang F., Xu X., Chen H., Guo Y., Han J., Ni K., Ding G. *Ground Plane Matters: Picking Up Ground Plane Prior in Monocular 3D Object Detection.* arXiv:2211.01556, 2022 (bản preprint; không tìm thấy venue).
20. Yang G., Ramanan D. *Upgrading Optical Flow to 3D Scene Flow through Optical Expansion.* CVPR 2020 (định nghĩa MiD; chưa đối chiếu Crossref).
21. Yang L., Kang B., Huang Z., Zhao Z., Xu X., Feng J., Zhao H. *Depth Anything V2.* NeurIPS 37, 2024, pp. 21875–21911. doi:10.52202/079017-0688. Checkpoint dùng: depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf, revision fd2c220.
22. Zhang Y., Lu J., Zhou J. *Objects are Different: Flexible Monocular 3D Object Detection* (MonoFlex). CVPR 2021, pp. 3288–3297. doi:10.1109/CVPR46437.2021.00330
23. Zhu J., Fang Y. *Learning Object-Specific Distance From a Monocular Image.* ICCV 2019, pp. 3838–3847. doi:10.1109/ICCV.2019.00394
24. *Vehicle Type Image Dataset (Version 2) VTID2.* Mendeley Data, doi:10.17632/htsngg9tpc, giấy phép CC BY 4.0. (Tác giả và năm chưa đối chiếu Crossref; số ảnh trong bản tải về là 4.793.)
25. Qin D. et al. *MobileNetV4: Universal Models for the Mobile Ecosystem.* ECCV 2024. (Chưa đối chiếu Crossref.) Trọng số: timm `mobilenetv4_conv_small.e2400_r224_in1k`.
26. Guo C., Pleiss G., Sun Y., Weinberger K. Q. *On Calibration of Modern Neural Networks.* ICML 2017, PMLR 70, pp. 1321–1330. (Chưa đối chiếu Crossref.)
27. Ling H. et al. *Learning Optical Expansion from Scale Matching* (TPCV). CVPR 2023, pp. 5445–5454. (Chưa đối chiếu Crossref.) Checkpoint: `cscv_kitti_42.08.pth`, repo github.com/HanLingsgjk/CSCV (BSD-3, commit 8406de1).
28. Ling H., Sun Q. *ScaleFlow++: Robust and Accurate Estimation of 3D Motion from Monocular Camera.* arXiv:2407.09797, 2024 (preprint; không tìm thấy venue).
29. Menze M., Geiger A. *Object Scene Flow for Autonomous Vehicles.* CVPR 2015 (KITTI Scene Flow 2015). (Chưa đối chiếu Crossref.)
