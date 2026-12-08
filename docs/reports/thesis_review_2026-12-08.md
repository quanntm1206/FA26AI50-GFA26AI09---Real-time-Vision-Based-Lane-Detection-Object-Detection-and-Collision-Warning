# Biên bản chấm thử KLTN — FA26AI50 / GFA26AI09 (mô phỏng hội đồng 5 người)

**Ngày:** 2026-12-08 · **Đối tượng:** `FA26AI50_Thesis_short_v10.docx` (99 trang, 52.815 từ) + repo GitHub (nhánh `main` HEAD `9f225d9a`, liếc các nhánh phụ).
**Phạm vi:** Report + Product/Repo. **Chưa chấm Presentation** (chưa có slide).
**Lưu ý:** Rubric do hội đồng mô phỏng tự dựng theo cấu trúc template "FPT Capstone Project Document", không phải rubric chính thức của trường → đối chiếu lại với rubric khóa trước khi dùng điểm.

## TL;DR

- **Điểm hội đồng: 6.8/10 (thô) → ~6.9/10 sau khi sửa fact. Xếp loại: Fair (Khá, cận dưới).** 5 thành viên lệch nhau ≤0.33 điểm tổng → đồng thuận cao.
- **Mạnh:** trung thực khoa học hiếm thấy (báo cáo đủ negative results, post-hoc được gắn nhãn, Table 7.1 có mức bằng chứng); root-cause false warning rõ (xe ngoài làn lọt vào ego-lane polygon); app Android chạy thật trên A73 (GPU + HTP), 42/43 canonical numbers khớp repo.
- **Kéo điểm xuống:** (1) repo hygiene và reproducibility (B1/B4/B5 trung bình 4.6–5.6); (2) cơ sở bằng chứng mỏng cho kết luận "positive" S12 (best-of-14 trên segment dùng lại, ABBA fail, chủ dự án override); (3) không có Abstract, 99 trang, mật độ thuật ngữ nội bộ quá cao; (4) git có 892/892 commit từ một tác giả trong khi nhóm có 3 người.
- **Việc gấp nhất trước bảo vệ:** thêm Abstract; hạ S12 từ "contribution" xuống "hypothesis"; xử lý câu hỏi đóng góp từng thành viên; đẩy 56 commit local của `final_RP` lên (nhánh đang **diverged**: ahead 56, behind 45); khai báo dependencies và đánh dấu test cần data.

## 1. Hội đồng

| # | Vai | Trọng tâm |
|---|---|---|
| CT | Chủ tịch — giảng viên CV/ADAS | Đóng góp, RQ, tính mạch lạc, phạm vi |
| TK | Thư ký — hình thức | Format, template, trích dẫn, ngôn ngữ |
| PB1 | Phản biện 1 — ML/CV methodology | Data, leakage, label, thống kê, baseline |
| PB2 | Phản biện 2 — SWE/MLOps/mobile | Repo, code, test, deploy on-device |
| UV | Ủy viên ngoài — industry ADAS/an toàn | Tính thực tiễn, ngưỡng FCW, đạo đức, teamwork |

Mỗi thành viên chấm **độc lập, song song** trên cùng một evidence pack, gồm text dump docx, format audit đo bằng python-docx/Word COM/PyMuPDF, repo audit, kết quả test và cross-check số liệu.

## 2. Bảng điểm (0–10)

| Mục | Trọng số | CT | TK | PB1 | PB2 | UV | **TB** | Lệch max |
|---|---|---|---|---|---|---|---|---|
| A1 Format & trình bày | 10% | 7.0 | 5.5 | 7.5 | 7.0 | 7.0 | **6.8** | 2.0 ⚠ |
| A2 Cấu trúc theo template | 8% | 7.5 | 7.0 | 8.5 | 8.0 | 8.5 | **7.9** | 1.5 |
| A3 SotA & trích dẫn | 7% | 7.5 | 7.5 | 7.5 | 7.0 | 7.5 | **7.4** | 0.5 |
| A4 Methodology & rigor | 12% | 8.0 | 7.5 | 7.0 | 8.0 | 8.5 | **7.8** | 1.5 |
| A5 Results & discussion | 10% | 7.5 | 7.5 | 8.0 | 8.0 | 7.5 | **7.7** | 0.5 |
| A6 Ngôn ngữ | 3% | 7.5 | 6.0 | 7.5 | 7.0 | 8.0 | **7.2** | 2.0 ⚠ |
| B1 Cấu trúc repo | 10% | 5.5 | 6.0 | 6.0 | 5.0 | 5.5 | **5.6** | 1.0 |
| B2 README/docs | 10% | 7.0 | 7.0 | 7.0 | 7.0 | 7.5 | **7.1** | 0.5 |
| B3 Code quality | 10% | 6.5 | 6.5 | 6.5 | 7.0 | 6.5 | **6.6** | 0.5 |
| B4 Test & reproducibility | 10% | 6.0 | 5.5 | 5.0 | 5.0 | 5.0 | **5.3** | 1.0 |
| B5 Git hygiene | 5% | 5.5 | 5.0 | 5.0 | 4.0 | 3.5 | **4.6** | 2.0 ⚠ |
| B6 Report↔repo | 5% | 8.0 | 7.0 | 8.0 | 7.0 | 7.0 | **7.4** | 1.0 |
| **Tổng có trọng số** | | **6.90** | **6.57** | **6.90** | **6.75** | **6.90** | **6.80** | 0.33 |

**Tranh luận (lệch ≥1.5 điểm):**
- **A1:** TK chấm 5.5 vì đo trực tiếp lỗi form (caption gõ tay, bảng 8pt, trang trắng, bảng gãy trang). Các thành viên khác chủ yếu dựa evidence pack. Hội đồng giữ ý kiến TK: form là phần sửa rẻ nhất nhưng đang mất điểm nhiều nhất trong Report.
- **A6:** TK (6.0) phạt nặng việc lạm dụng nhãn nội bộ. UV (8.0) đánh giá tiếng Anh rõ ràng. Hai ý không mâu thuẫn: văn tốt, nhưng thuật ngữ làm người ngoài không đọc nổi.
- **B5:** UV (3.5) và PB2 (4.0) coi 892/892 commit của một người là rủi ro chấm điểm cá nhân. CT (5.5) cân thêm `.gitignore` tốt và không lộ secret.

### Đính chính fact sau khi chấm (thư ký tổng hợp đã kiểm lại)

Evidence pack ban đầu có 2 fact sai. Cả 5 phiếu đều bị ảnh hưởng:

1. **"Thesis nằm trên `final_RP`, chưa merge vào main" là SAI với remote.** `git merge-base --is-ancestor origin/final_RP origin/main` cho kết quả *IS merged*, và `main` có `docs/reports/final/capstone_drafts/` (ch1–ch6, `build_docx.py`, `canonical_numbers.json`). Vấn đề thật là **nhánh `final_RP` local diverged: ahead 56, behind 45** so với `origin/final_RP`. 56 commit gồm các vòng sửa report gần nhất ("defence simulation round 2"…) **chưa có trên GitHub**. Appendix E ghi "All code is on the main branch (merged from final_RP)": đúng với snapshot cũ, sai với bản v10.
2. **"Full suite không chạy được / zero verdicts" là phóng đại.** Khi chạy với `--continue-on-collection-errors` (Python 3.11.9), kết quả là `55 failed, 2144 passed, 32 skipped, 21 errors in 243.04s`. Suite vẫn chạy được phần lớn, nhưng có 55 fail và 21 lỗi collection.
3. `scripts/check_numbers.py` trả về **exit 1** khi có problem (đã kiểm lại; con số "exit 0" trong log cũ là artefact của pipe). Hai hit STALE là chỗ báo cáo cố ý nhắc giá trị cũ, tức false positive của checker.

**Điểm sau đính chính (ước lượng của thư ký):** B4 5.3→5.8 và B6 7.4→7.9 → tổng **≈6.9/10**. Xếp loại không đổi: **Fair**.

## 3. Điểm mạnh (≥3/5 thành viên nêu)

1. **Trung thực khoa học.** Báo cáo ghi rõ target A1 bị đổi từ 1/h sang 17.2/h sau khi có kết quả (thesis L124–126). S12 được gọi là "hypothesis, not a result" (L1178). Kết luận về OURS_PC được rút lại sau batch b3 (L1051). Có 43 candidate, phần lớn là FAIL, và Table 7.1 có mức bằng chứng.
2. **Root-cause analysis rõ.** Phần lớn false warning đến từ xe không nằm trong làn mình nhưng lọt vào ego-lane polygon (L148, L1206). CARLA oracle ladder tách được loss do rule, perception và estimation. Kết quả audible 0/7 so với mốc NHTSA được báo cáo thẳng.
3. **Engineering thật end-to-end.** Detector chạy GPU, lane student chạy HTP trên Galaxy A73, đạt T10 12.17 Hz lúc máy mát. Có 266 file Kotlin/Java, 118 file test, sha256 cho model, và Table 5.2 liệt kê mọi lần thử int8 kèm nguyên nhân thất bại.
4. **Số liệu nhất quán.** 42/43 canonical numbers khớp nguyên văn; số thứ 43 khớp nhưng viết khác dạng (`[3.0, 17.4]`). Bảng laser tính lại khớp (MAE 0.444, 2.34%). Lệnh reproduce trong README pass: `30 passed, 1 skipped`.

## 4. Findings hợp nhất

Ký hiệu: L = dòng trong text dump của docx, p. = trang PDF. Cột "Ai nêu" ghi các thành viên đã nêu finding. Finding được ≥2 người nêu được ưu tiên.

### Critical

| # | Vị trí | Vấn đề | Sửa | Ai nêu |
|---|---|---|---|---|
| C1 | Front matter (L19–25) | **Không có Abstract/Executive Summary.** Báo cáo dài 99 trang, file tên "short". | Thêm Abstract 250–300 từ ngay sau cover: bài toán, phương pháp, 3 con số chính, câu trả lời RQ1–4, giới hạn | CT, TK, UV |
| C2 | L978, Table 6.5, L1220 (C3) | **S12 bị over-claim.** Đây là best-of-14 trên segment dùng lại, không hiệu chỉnh multiplicity. Chỉ bỏ được 6/78 invalid onset. ABBA trên phone fail, nhưng chủ dự án override và vẫn để làm default. | Hạ C3 từ contribution xuống exploratory hypothesis. Báo cáo interval đã hiệu chỉnh Holm/Bonferroni cho 14 candidate. Để S12 sau feature flag | CT, PB1, UV |
| C3 | L178, L628, L1239 | **Label threat không tái lập được:** kappa 0.070 (owner gắn 71 cờ, labeller 2 gắn 3). Label không blind. Không đo được miss rate. Claim "valid threats = 97" và trade-off của RQ3 đứng trên nền này. | Ghi rõ claim về valid-threat chỉ là exploratory. Làm blind double-label một mẫu phân tầng. Label threat từ full video để tính recall với Wilson CI | CT, PB1, UV |
| C4 | Git + Table 2.1 + VI.4 | **892/892 commit từ một tác giả** trong nhóm 3 người. Phân vai giữa README và thesis không khớp: README ghi Quân làm lane, objects, app; thesis ghi Quân làm lane, app. Personal Reflection viết chung, không nêu đóng góp cá nhân. | Thêm bảng đóng góp từng thành viên có bằng chứng: workspace trong `Phân chia/`, file, branch, commit `856e08c8`. Giải thích vì sao history dồn về một người. Thêm `CONTRIBUTORS.md` | CT, PB2, UV |
| C5 | `pyproject.toml` + `tests/` | `dependencies = []` nên core deps không được khai báo (torch, pandas, psutil, openpyxl, sklearn, flask). Full suite: 55 failed, 21 lỗi collection. Có path tuyệt đối `E:\FA26AI71_Quan\...`. `scripts/audit_expansion_datasets.py:139` dùng cú pháp f-string chỉ chạy trên 3.12. Python lệch giữa các nơi: 3.10 (pyproject), 3.10/3.11 (envs), 3.12 (README). Không có CI. | Khai báo deps và lock file. Thêm marker `needs_data`/`needs_torch`. Chốt một phiên bản Python. Thêm GitHub Actions chạy `tests/ext75` và `check_numbers.py` | cả 5 |
| C6 | UV: thesis L1207, L1243 | **Hệ thống chưa đạt mục tiêu an toàn của chính nó:** audible 0/7 so với NHTSA, false warning 24–27/h, miss rate chưa biết. Nhưng Abstract/Significance (I.5) chưa nói thẳng điều này. | Đưa vào Abstract và Kết luận một câu rõ ràng: "prototype not fit for use as FCW". Hạ giọng Section I.5 | UV, CT |

### Major

| # | Vị trí | Vấn đề | Sửa | Ai nêu |
|---|---|---|---|---|
| M1 | Toàn báo cáo | **Phạm vi quá rộng** với khóa luận 3 người: lane, object, depth, tracking, TTC, map gate, CARLA, so sánh 6 hệ thống, app, thermal. Có 58 bảng, 23 hình, phụ lục ~28 trang. | Giữ body ≈45 trang, chỉ phục vụ trả lời RQ1–4. Chuyển register 79 amendments và Appendix C ra supplement/repo | CT, TK |
| M2 | L360, L626, L916 | **"Self-registered protocol" bị nói quá.** Protocol do một tác giả viết, không có timestamp bên ngoài, và có amendment post-hoc. | Đổi tên thành "internal change log with commit order". Dẫn hash commit cặp "protocol: amendment N … before the change". Lần drive sau dùng signed tag hoặc OSF | CT, PB1 |
| M3 | Table 0.1 (L46) | **Quá tải nhãn nội bộ** (on40, geo_hold, ekf_h, S0/S12, D-d, F13, A73…). Bản thân Table 0.1 thừa nhận cùng một nhãn mang nghĩa khác nhau ở các phần khác nhau. | Dùng tên dễ hiểu trong body (ví dụ "40 m distance gate"). Mỗi nhãn chỉ một nghĩa. Mã nội bộ đưa vào glossary hoặc code font | TK, CT, UV |
| M4 | Toàn docx | **Caption và cross-reference gõ tay:** 0 field SEQ, 0 field REF, khoảng 120 tham chiếu dạng text thường. | Dùng Insert Caption (kèm chapter numbering) và Cross-reference, sau đó Ctrl+A → F9. Đổi heading numbering sang multilevel list | TK, CT |
| M5 | p.12, 30, 40, 45, 60, 88–89 | **Chữ trong bảng 8pt** (≈1/3 toàn văn). Bảng gãy trang mà không lặp header: caption và header Table 6.8 nằm cuối p.60; Table 6.2 gãy qua p.45–46. | Đặt cỡ chữ bảng tối thiểu 9–10pt, dùng section landscape cho bảng rộng. Bật "Repeat as header row" và tắt "Allow row to break across pages". Đặt caption ở chế độ "Keep with next" | TK |
| M6 | L124–126, Table 7.1 | Target A1 đổi 1→17.2/h sau khi có kết quả, nhưng 17.2 vẫn được dùng làm benchmark ở headline. | Viết lại RQ1 theo kiểu mô tả "rate + CI so với dải các hệ thống so sánh". Chuyển 17.2 xuống footnote | CT, PB1 |
| M7 | L569, L832 | **Leakage chưa loại trừ:** chưa có ánh xạ giữa frame dùng train detector/lane student và 11 segment dùng đánh giá cảnh báo. | Công bố bảng segment↔frame ID, hoặc retrain không dùng các frame đó rồi chạy lại so sánh | PB1 |
| M8 | L1045, L1104 | **So sánh baseline chưa công bằng:** OURS được tune trên chính 11 segment, baseline thì không. 12 cặp so sánh chưa hiệu chỉnh multiplicity. | Re-tune baseline trên 4 segment dev với cùng budget, hoặc chỉ báo cáo phần held-out. Thêm bản Table 6.7 đã hiệu chỉnh | PB1 |
| M9 | L906, L1242 | **Xe hai bánh** (nhóm chủ đạo ở VN) là lớp xử lý kém nhất: range overestimate tới +73%, rider bị gán thành pedestrian. Không có kịch bản FCW riêng cho motorbike. | Báo cáo subset motorbike-lead, hoặc giới hạn claim rõ cho ô tô | UV |
| M10 | L276 | Ngưỡng TTC 2.7 s/1.5 s do nhóm tự chọn. 1.5 s thấp hơn mốc 1.7–2.4 s mà báo cáo tự dẫn. | Lập luận bằng reaction-time budget, hoặc nâng audible lên ≥2.0 s rồi đo lại false warning | UV |
| M11 | Repo `apps/android/app/src/proto/assets/scenarios/*.mp4` | **10 clip đường thật (~187 MB) commit thẳng vào git**, không dùng LFS, trong khi README/thesis ghi raw video không công bố. Blur recall chưa đo. Dịch vụ LLM nhận frame chưa được ghi lại (L642). | Xác nhận clip đã blur hoặc là synthetic. Chuyển sang Release/LFS. Đo blur recall trên ~200 frame. Ghi tên provider và điều khoản dữ liệu | CT, PB2, UV |
| M12 | `final_RP` local | **Branch diverged (ahead 56/behind 45)**; bản report mới nhất chưa có trên GitHub. | Rebase hoặc merge với `origin/final_RP`, push (**không force-push**), merge vào main, gắn tag `v1.0-defence` | thư ký (đính chính) |
| M13 | Repo root | Không có LICENSE, trong khi THIRD_PARTY.md có code flowpilot GPL-3.0. | Chọn license tương thích, ghi rõ phần nào là derived | PB2, UV, PB1 |
| M14 | 136 file | Path tuyệt đối chứa username, ví dụ `phone_models_manifest.json:3` `/home/admin_mugen/...`, `carla_adverse_weather_protocol_p4_v1.json:63` `C:/Users/Admin/...`. | Đổi sang path tương đối hoặc env var. Thêm pre-commit hook chặn | PB2, CT |
| M15 | L1035, Table 6.6 | CARLA closed-loop "22/22 avoided" là in-sample, scripted, rerun sau khi fix bug, và E4 không phải rule đang ship. | Gọi là "feasibility demo". Chạy rule đang ship trên seed mới với R30 đã đóng băng | PB1 |
| M16 | VI.1.5, NFR1 | Máy nóng chỉ đạt 9.80 và 5.17 Hz. Chưa có end-to-end latency (camera → âm thanh). | Báo cáo latency budget. Đặt T10 lúc máy nóng làm tiêu chí chấp nhận | UV, PB2 |

### Minor (tóm tắt)

- **Form:** p.9 trắng. Caption style giống body text, nên cho bold/italic 10pt. Heading H4 lúc có số lúc không, H3 "3.5 Tracking" dính sát bảng ở p.30. PDF không có bookmark, docx thiếu Title property. Figure 4.4 có chữ quá nhỏ, cần export 300 dpi với chữ ≥8pt. Cover không đồng nhất dấu tên ("Nguyen Tran Minh Quan" so với "Nguyễn Trần Minh Quân").
- **Body typography:** Calibri 11, giãn dòng 1.08, căn trái. Cần **đối chiếu template FPT của khóa**. TK nêu font/giãn dòng phổ biến khác (TNR 13 hoặc Calibri 12, 1.3–1.5, justified), nhưng chưa xác minh được với văn bản chính thức.
- **Trích dẫn:** 67 reference, thứ tự lần trích đầu [1]–[67] đúng. Một số entry thiếu volume/pages/DOI ([11], [30], [25], [60]–[61]). Web entry chỉ có link trang chủ ([31], [32], [48]). Có entry chỉ có arXiv ([24], [4], [59]). Mảng FCW/monocular-TTC peer-reviewed còn mỏng.
- **Spelling:** Word cờ 825 chỗ, hầu hết là thuật ngữ kỹ thuật. Chính tả British nhất quán (licence ×12, labeller ×17, không lẫn kiểu US).
- **Repo:** 246 script rời trong `scripts/`, 58 file có date stamp trong tên, 80 file trùng kiểu `_vN`, prefix theo tên người. Thư mục `Phân chia/` dùng ký tự non-ASCII. `object_rv2/` song song, không rõ có ship hay không. Không có architecture doc. Tên repo lệch nhau (FA26AI50/FA26AI71/GFA26AI09). `bdd100k_train.json` 8.3 MB nằm trong git. `AdasPipeline.kt` dài 1.291 dòng. `safe_gap.py` có fallback nuốt lỗi rồi trả None.
- **Số liệu:** Appendix E ghi "27 passed", hiện tại `tests/ext75` cho 30 passed. Chưa ghi app commit cho các lần chạy OURS; nên nhúng `git describe` vào BuildConfig.
- **Quản lý dự án:** WBS là log nhìn lại (phase 2–7 chỉ trong 12/11–28/11), không phải kế hoạch. Risk table thiếu likelihood/severity.

## 5. Top 10 việc sửa trước bảo vệ (theo thứ tự ưu tiên)

| # | Việc | Ảnh hưởng | Công sức |
|---|---|---|---|
| 1 | Viết **Abstract** 1 trang: 4 câu trả lời RQ, số chính, và câu "not fit for use as FCW" | A2, A5 | Nhỏ |
| 2 | **Bảng đóng góp từng thành viên** có bằng chứng; sửa chỗ lệch vai giữa README và thesis | B5, câu hỏi chắc chắn bị hỏi | Nhỏ |
| 3 | Hạ **S12/C3** xuống hypothesis; bỏ chữ "positive result" ở Contributions/Kết luận; thêm interval đã hiệu chỉnh multiplicity | A4, A5 | Nhỏ |
| 4 | Đổi "self-registered/pre-registration" thành "internal change log", dẫn hash commit | A4 | Nhỏ |
| 5 | **Đồng bộ git:** xử lý `final_RP` diverged, push, merge main, gắn tag defence; sửa câu trong Appendix E | B5, B6 | Nhỏ |
| 6 | Chuyển caption/cross-ref sang field (SEQ/REF), xóa p.9 trắng, sửa bảng gãy trang, tăng chữ bảng ≥9pt, bật bookmark khi xuất PDF | A1 | Vừa |
| 7 | Khai báo deps trong `pyproject`, chốt Python, thêm marker cho test cần data/torch, sửa f-string ở `:139`, thêm CI | B4 | Vừa |
| 8 | Xử lý **10 clip mp4** (xác nhận blur hoặc chuyển ra Release/LFS) và thêm LICENSE | B5, đạo đức | Nhỏ–vừa |
| 9 | Rút gọn nhãn nội bộ trong body; Table 7.1 mỗi RQ chỉ một câu trả lời | A6, A5 | Vừa |
| 10 | Gom `scripts/` theo stage và thêm `scripts/INDEX.md`; README có mục "Naming" và đường chạy chính thức | B1, B2 | Vừa |

## 6. Ngân hàng câu hỏi chất vấn (gộp, đã khử trùng)

| # | Câu hỏi | Câu trả lời tốt phải có |
|---|---|---|
| Q1 | Git có 892 commit đều của một người. Đóng góp của từng người trong 3 thành viên là gì? | Bằng chứng theo người (workspace, file, branch, commit `856e08c8`); lý do history dồn về một tác giả; map C1–C5 sang người |
| Q2 | S12 là phát hiện thật hay chỉ là kết quả chọn best-of-14 trên segment dùng lại? Tại sao ship khi ABBA fail? | Thừa nhận vấn đề multiplicity, nêu interval đã hiệu chỉnh, nói rõ default nên tắt hoặc gắn flag tới khi có drive mới |
| Q3 | Đổi target A1 sau khi có kết quả thì "Not met" còn ý nghĩa gì? | Nêu claim gốc 1/h, coi 17.2 là benchmark, trả lời RQ1 theo hướng mô tả + CI |
| Q4 | Kappa 0.070 thì claim nào của RQ3 còn đứng được? | Tách false-warning rate (kappa 0.990 sau review) khỏi claim về threat; quy trình relabel blind |
| Q5 | Một tác giả thì "registered" nghĩa là gì? | Không có timestamp ngoài; dẫn thứ tự commit; đếm số amendment post-hoc; kế hoạch dùng OSF/signed tag |
| Q6 | Có leakage giữa frame train detector/lane và 11 segment đánh giá không? | Ánh xạ frame↔segment, hoặc thừa nhận và nêu chi phí retrain |
| Q7 | Ngưỡng audible 1.5 s thấp hơn mốc 1.7–2.4 s. Sao không nâng lên? | Reaction-time budget, chi phí false warning khi nâng ngưỡng, thừa nhận tier này chưa dùng được |
| Q8 | Xe máy chiếm đa số ở TP.HCM. Hiệu năng trên lead là xe hai bánh thế nào? | Số theo class (+73% range error, rider bị gán pedestrian), giới hạn claim, hướng sửa |
| Q9 | 24–27 false warning/h có chấp nhận được không, và ai sẽ dùng? | Thừa nhận là không; giải thích rủi ro alert fatigue |
| Q10 | Kết luận về timing đến từ CARLA. Làm sao biết nó chuyển sang được đường thật? | Độ trung thực của simulator, n=31, những gì chưa test, giới hạn claim |
| Q11 | Full pytest có 55 fail và 21 lỗi collection. Đường tái lập chính thức là gì? | `ch4c_tables.py` + `tests/ext75` (30 passed); các tầng test cần gì; cam kết dùng marker và CI |
| Q12 | Làm sao biết APK tôi cài là bản đã benchmark? | sha256 của APK và model, release tag, thiếu app commit trong log, đề xuất nhúng `git describe` |
| Q13 | Repo có clip đường thật trong khi báo cáo nói không công bố video. Giải thích thế nào? | Clip thật hay synthetic, đã blur chưa, consent, xử lý history, điều khoản LLM, trạng thái ethics exemption |
| Q14 | Caption gõ tay: nếu chèn thêm một bảng thì chuyện gì xảy ra với "Table 6.7"? | Thừa nhận và chuyển sang field |
| Q15 | Đóng góp mới so với 6 hệ thống open-source là gì? | Novelty nằm ở same-protocol evaluation và failure analysis; pipeline ghép từ các phần đã công bố |

## 7. Bằng chứng & cách tái lập kiểm tra

| Kiểm tra | Lệnh | Kết quả |
|---|---|---|
| Docx stats | Word COM `ComputeStatistics` | 99 trang, 52.815 từ |
| Fields | python-docx + Word COM | 3 TOC, 166 PAGEREF, 0 SEQ, 0 REF |
| Font PDF | PyMuPDF spans | 11pt 213.640 ký tự, 8pt 109.068 ký tự; Calibri |
| Reproduce README | `python scripts/ext75/ch4c_tables.py` → `python -m pytest -q tests/ext75` | exit 0 → `30 passed, 1 skipped in 3.77s` |
| Full suite (3.11.9) | `pytest -q tests --continue-on-collection-errors` | `55 failed, 2144 passed, 32 skipped, 21 errors in 243.04s` |
| Gates suite (3.12) | `pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"` | 16 lỗi collection (env thiếu deps) |
| Numbers | `python scripts/check_numbers.py` | `checked 43 canonical numbers in 9 files; 2 problem(s)`, exit 1 (2 false positive) |
| Docx ↔ canonical | đối chiếu `canonical_numbers.json` với text docx | 42/43 khớp nguyên văn, 1 khớp khác định dạng |
| Merge status | `git merge-base --is-ancestor origin/final_RP origin/main` | merged; local `final_RP` ahead 56 / behind 45 |
| Commit authors | `git shortlog -sne HEAD` (main) | 892 commit, 1 tác giả (2 email) |

**Giới hạn của biên bản:** Các thành viên đọc sâu theo vai và chỉ đọc lướt phần còn lại (tự đánh giá confidence: medium ×5). Chưa build APK, chưa chạy model. Các mốc chuẩn NHTSA/Euro NCAP/ISO 15623 lấy theo trích dẫn trong chính báo cáo, chưa đối chiếu nguồn gốc. Ngưỡng "1–2 false/h chấp nhận được" là ý kiến kinh nghiệm của UV, chưa xác minh. Chưa chấm phần Presentation.
