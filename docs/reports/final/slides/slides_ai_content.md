# Defence slides, AI part: content (slides in English, speaker notes in Vietnamese)

Project: Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance. Group FA26AI50_GFA26AI09.
Source of every number: the thesis docx (`FA26AI50_GFA26AI09.docx`, drafts in `docs/reports/final/capstone_drafts/`). Section numbers in "If asked" point to it.

How to read a slide block: **On slide** = text to put on the slide; **Visual** = figure, table or clip (paths relative to `docs/reports/final/capstone_drafts/` unless a clip); **Notes** = what to say (Vietnamese); **If asked** = short defence with the thesis section.
Layout hint per slide: T = title only + big figure, B = title + bullets, F = figure left + bullets right, V = video, 2C = two columns.

Standing rules for the speaker:
- Say "valid-threat onsets", never "recall" or "threats caught" for the 97 / 69 / 63 counts (an onset count: one threat can give several onsets).
- Say "hypothesis for a new drive" for S12; never "we solved the false-warning problem".
- Say "no claim of safety". The app is a research prototype.
- Clips are illustrative: the windows were chosen by the number of warnings, not by correctness.

---

# Main deck

## Slide 1. Title (T)
**On slide:** Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance. AI part. Group FA26AI50_GFA26AI09: Nguyen Tran Minh Quan (Leader), Do Khang, Triet. Supervisor: Nguyễn Xuân Huy. External supervisor: Nguyễn Quốc Trung. Student codes: <fill in>.
**Notes (VN):** Chào hội đồng. Phần AI của nhóm xây dựng và đánh giá một hệ cảnh báo va chạm phía trước chỉ dùng một camera điện thoại. Điểm khác với nhiều đề tài là nhóm đo cả cảnh báo đúng lẫn cảnh báo sai, và báo cáo cả những gì không hiệu quả.
**If asked:** Phạm vi: chỉ phần AI (perception, warning logic, evaluation, on-device deployment), không gồm giao diện hay service (§1.6).

## Slide 2. A warning that is often false is not harmless (F)
**On slide:**
- Forward collision warning (FCW) on one phone camera: no radar, runs on the device
- Drivers who meet false alarms learn to ignore the system
- So quality is a pair: warnings that were right and in time, and warnings that were wrong
- Valid warning = a vehicle in the actual or intended path at the moment of warning (IVBSS field test)
**Visual:** `charts/fig_teaser.png` (Figure 1.1, concept sketch, not measured data).
**Notes (VN):** FCW sai thường xuyên sẽ bị người lái tắt hoặc bỏ qua, nên chỉ đếm số lần cảnh báo đúng là chưa đủ. Nhóm dùng định nghĩa "valid warning" của chương trình thử nghiệm thực địa IVBSS để chấm từng cảnh báo là đúng hay sai. Hình là minh họa khái niệm: xe ở làn ngược chiều bị đa giác làn của xe mình bao vào, và tốc độ áp sát làm TTC ngắn.
**If asked:** Parasuraman 1997 và IVBSS 2011 được trích ở §1.1. Hình 1.1 là sơ đồ minh họa, không phải số đo.

## Slide 3. Why it is hard (B)
**On slide:**
- One camera gives no direct range: distance and TTC are inferred from box size and road geometry
- Which vehicle is the lead? An oncoming or adjacent car can look closer and faster than the lead
- A phone is a constrained computer: it throttles when hot
- Almost no ground truth on real roads: a person must judge each warning
**Notes (VN):** Bốn khó khăn định hình toàn bộ đề tài. Quan trọng nhất là khó khăn thứ hai: chọn đúng xe dẫn. Trong dữ liệu của nhóm, đây là nguồn gây cảnh báo sai lớn nhất. Khó khăn thứ tư giải thích vì sao nhóm phải tự gán nhãn và phải nói rõ giới hạn của nhãn.
**If asked:** §1.2.

## Slide 4. Four research questions, four contributions (2C)
**On slide:**
- RQ1 false warnings: which signals reduce false warnings without losing real threats?
- RQ2 limits: where does a threshold-based FCW lose warning time?
- RQ3 comparison: how does it compare with open-source systems under one protocol?
- RQ4 feasibility: does it run in real time (10 Hz) on a mid-range phone?
- C1 pipeline with measured deployment; C2 root cause and a self-registered record; C3 one positive result; C4 same-protocol comparison and one-factor ablation
**Visual:** Table 0.1 of the thesis (Contributions and evidence), reduced.
**Notes (VN):** Bốn câu hỏi được trả lời theo thứ tự trình bày: RQ1 và RQ2 ở chương 4.3 và 4.4, RQ3 ở 4.5, RQ4 ở chương 5. Bốn đóng góp C1 đến C4 tương ứng. Chú ý đóng góp C3 là "một kết quả dương", không phải "một giải pháp".
**If asked:** Table 0.1 và §1.3, §1.5.

## Slide 5. The pipeline on the phone (F)
**On slide:**
- Detector D-d on the GPU (LiteRT fp16, 544×960); lane student (UFLDv2) on the HTP (QDQ, 16-bit activations and per-channel 8-bit weights)
- Tracking, range (v2m), TTC (ekf_h), TTC gate on40, lead selection (geo_hold)
- Map gate S12: offline OpenStreetMap divided-road gate
- Level 1 (visual) at TTC ≤ 2.7 s; level 2 (audible, shown as IMMINENT) at TTC ≤ 1.5 s
**Visual:** `charts/fig_d1_pipeline.png` (Figure 3.1).
**Notes (VN):** Toàn bộ chuỗi chạy trên điện thoại Samsung Galaxy A73. Detector chạy trên GPU, mô hình làn chạy trên NPU Hexagon. Các bước sau gồm tracking, ước lượng khoảng cách và TTC, chọn xe dẫn, rồi hai mức cảnh báo. S12 là cổng bản đồ offline, chỉ tác động trên đường có dải phân cách.
**If asked:** §3.2 (3.2.1 đến 3.2.8). S0 là stack không có cổng bản đồ; S12 = S0 + cổng bản đồ và là hệ được ship (§3.2).

## Slide 6. How the evidence was produced (F)
**On slide:**
- 76 numbered self-registered amendments (no key for 40; 39 only as addenda): candidate, data, metric, gate and decision rule written in a version-controlled file before scoring
- Post-hoc choices and one owner override are flagged (Appendix A)
- Valid / invalid label from IVBSS; owner is the final labeller; second person labelled half
- Leave-one-segment-out (LOSO) selection; paired segment bootstrap (10,000 resamples); A-B-B-A tests on the phone
**Visual:** `charts/fig_d4_protocol.png` (Figure 3.4).
**Notes (VN):** Đây không phải đăng ký trước độc lập: là một file giao thức tự quản lý trong repo, kiểm chứng được qua lịch sử commit. Nhóm đánh dấu rõ chỗ nào quyết định sau khi thấy số (ví dụ addendum 75h, rule R30) và một lần owner override. Bootstrap lấy segment làm đơn vị vì onset trong cùng segment không độc lập.
**If asked:** §3.4, §4.3.1, Appendix A. Không gọi đây là "pre-registration" độc lập.

## Slide 7. Data: one drive, one phone (F)
**On slide:**
- A73 drive: 15 segments, 4.31 h: 4 development (1.33 h) and 11 test (2.98 h, 87 valid threats)
- One driver (an author), one city, one phone and mount, daytime
- Public sets for components: CULane, BDD100K, KITTI, comma2k19; CARLA for simulation
- Hot-spot: no hold-out drive; a new drive is future work
**Visual:** `charts/fig_d3_data.png` (Figure 4.1.1).
**Notes (VN):** Toàn bộ dữ liệu có nhãn trên đường thật đến từ một điện thoại, một tài xế, một thành phố, ban ngày. Đó là giới hạn lớn nhất của nghiên cứu. Nhóm không có drive thứ hai để kiểm lại, nên mọi kết luận cho S12 chỉ là giả thuyết.
**If asked:** §4.1; threats to validity §6.3.

## Slide 8. Perception components: some pass, some fail (F)
**On slide:**
- Pass: lane student F1 0.7685 (gate 0.755368); detector D-d TFLite mAP50 0.5788 (D-b 0.5748, gate 0.5673); PC tracker BoT-SORT IDF1 0.7117 (the phone runs a simple tracker); v2m AbsRel 0.0896; ekf_h TTC error 37.23 s to 0.60 s
- Fail: BDD100K line type 0.946 (gate 0.95); lane change 0.94 (gate 0.95); fidelity phone detector F13 0.4201 (threshold 0.4616)
- Not met: KITTI false warnings 1.637 per min (target ≤ 1.0); INT-01 17.9 fps on RTX 4060
**Visual:** Table 4.2.5 (gate scorecard), pass rows green, fail rows red.
**Notes (VN):** Bảng này là bảng điểm các cổng đã đăng ký. Nhóm cố ý để cả hàng fail trên slide: line type và lane change chưa đạt 0.95, fidelity của detector trên điện thoại so với bản PC chưa đạt, và mục tiêu false warning trên KITTI chưa đạt. Phần sau giải thích ý nghĩa của các fail này.
**If asked:** Table 4.2.5, §4.2. Lane parity 0.9033 là của bản export fp16 GPU đầu tiên và đã bị thay bởi bản HTP u16 (parity 0.953, Table 5.1).

## Slide 9. Range and TTC: from 37 s error to 0.6 s (F)
**On slide:**
- Rungs of a ladder: textbook class heights (B1), DisNet (B2), v2m, then ekf_h for TTC (the original app prior is a separate baseline row)
- v2m: AbsRel 0.0896; ekf_h: TTC mean absolute error 37.23 s (slope-of-distance TTC) to 0.60 s on the phone KITTI replay; the LS-5 rung reaches 1.14 s but warns falsely much more
- Rejected rungs: FUc (recall below gate), D5 (two gates failed on the phone), T3 (lost the real warning at 560 s)
**Visual:** `charts/fig_ladder.png` (Figure 4.2.1) and Table 3.3 (rungs).
**Notes (VN):** Khoảng cách và TTC được chọn từ một "bậc thang" các phương án, mỗi bậc có cổng chấp nhận. Hai bước tốt nhất là v2m và ekf_h. FUc, D5 và T3 đều bị loại, và lý do là gate chứ không phải chọn chủ quan.
**If asked:** §3.2.5, §4.2 (Distance and TTC), Table 4.2.3 và 4.2.4. Sai số TTC trên KITTI không đại diện cho đường Việt Nam.

## Slide 10. RQ1: where false warnings come from (F)
**On slide:**
- On three labelled development segments (1.0 h): 107 onsets, 62 invalid
- 66 % oncoming vehicles or vehicles beyond a median; 27 % side lane or road edge; 6 % cut-ins or ego lane change
- 94 %: the vehicle belonged to another lane but lay inside the ego-lane polygon
- 46 of 62 (74 %): a painted line separates the lead from the ego path
**Visual:** `charts/fig_rootcause.png` (Figure 4.3.1).
**Notes (VN):** Đa số cảnh báo sai là xe ngược chiều hoặc xe làn bên cạnh bị đa giác làn của xe mình bao vào. Lưu ý mẫu nhỏ: 62 onset sai, trong đó 53 từ một segment đô thị. Vì thế đây là chẩn đoán, chưa phải mô hình nhân quả.
**If asked:** §4.3.2. Phân tích này chưa có breakdown tương ứng cho 78 onset sai của tập test.

## Slide 11. 43 candidate fixes: almost all failed (F)
**On slide:**
- Table 4.3.1 summarises 43 candidate rows in five families; full list in Appendix C (Table C.4.13)
- 14 of the 43 rows were scored on the 11 test segments
- Only the map gate S12 passed a zero-loss gate on the A73 test segments
- Every rule using camera quantities alone failed its offline gate on the A73 data
**Visual:** Table 4.3.1 (five rows); `charts/fig_tradeoff.png` (Figure 4.3.2) on the next slide if space.
**Notes (VN):** Nhóm đã thử 43 hàng ứng viên: luật dựa trên range, tốc độ, tracker, hình dạng, mô hình làn fine-tune, và nhiều thứ khác. Gần như tất cả đều vừa loại bớt cảnh báo sai vừa loại mất cảnh báo đúng. Điều này không chứng minh ảnh thiếu thông tin: 46 trong 62 onset sai có vạch sơn ngăn cách xe với đường đi của xe mình, nhưng mô hình làn không dùng thông tin đó (§4.3.2). Fail chỉ cho biết các luật đã thử không đủ.
**If asked:** §4.3.3, Table C.4.13. Con số 14 trong 43 được đếm từ cột Result của bảng, một số hàng gộp nhiều luật.

## Slide 12. The one positive result, and everything that qualifies it (F)
**On slide:**
- S12: LOSO score +6; 6 of 78 invalid onsets removed; 0 of 87 valid threats lost; 26.2 to 24.2 false level-1 per hour
- Post-hoc bootstrap −2.02 [−3.84, −0.42] per hour; exact sign test p = 0.03 if onsets were independent (they are not)
- Best of 14 rows scored on the same reused test segments; no correction for multiple comparisons
- One reclassified threat turns the score to −4
- On-device A-B-B-A test failed; S12 became the default by an owner decision: a hypothesis for a new drive
**Visual:** Table 4.3.2 and `charts/fig_tradeoff.png` (Figure 4.3.2).
**Notes (VN):** Đây là slide cần nói chậm. S12 loại được 6 onset sai mà không mất threat nào, nhưng số tuyệt đối nhỏ, được chọn trong 14 ứng viên trên cùng các segment, và chỉ cần một nhãn threat đổi là điểm số đảo dấu. Thử nghiệm A-B-B-A trên điện thoại không xác nhận, và việc đặt S12 làm mặc định là quyết định của owner. Vì vậy nhóm coi đây là giả thuyết cho một drive mới.
**If asked:** §4.3.4. Cổng bản đồ chỉ tác động trên đường có dải phân cách nên loại ít onset; phần lớn onset sai nằm trên đường đô thị không có dải phân cách.

# Failure analysis block (what failed and why)

## Slide 13. Fail case 1: targets and gates that were not met (F)
**On slide:**
- KITTI false warnings: 1.637 per minute against a target of at most 1.0
- A73 false warnings: 24.2 per hour (S12) against a target of at most 1 per hour
- INT-01 pipeline speed: 17.9 fps (RTX 4060), 29.2 (RTX 5060 Ti) against at least 29.5
- Imminent tier gate: median audible TTC 0.90 s against ≥ 1.0 s; intra-rater kappa 0.0
- Why, KITTI only: the false rate rises from 0.585 on the PC to 1.637 on the phone in steps (detector path, tracker), and no single stage explains it (Section 5.3)
- Why, A73: vehicles of other lanes inside the ego-lane polygon (Section 4.3.2); INT-01 and the imminent tier fail for their own reasons (Sections 4.2, 4.4.3)
**Visual:** Table 4.2.5 fail rows; `charts/fig_gap.png` (Figure 5.3).
**Notes (VN):** Đây là các mục tiêu đã đăng ký nhưng không đạt, nhóm nói thẳng. False warning trên KITTI 1.637 mỗi phút so với mục tiêu 1.0; trên drive A73 là 24.2 mỗi giờ so với 1 mỗi giờ. Về nguyên nhân: trên KITTI, phân tích v28 cho thấy false warning tăng từ PC sang điện thoại qua nhiều bước (đường chạy detector, tracker đơn giản), không bước nào giải thích hết. Trên drive A73, nguyên nhân chính là xe làn khác nằm trong đa giác làn (§4.3.2); khoảng cách PC-phone không phải nguyên nhân chính. Với imminent tier, lý do kappa bằng 0 là mẫu retest chỉ có một threat imminent.
**If asked:** §4.2, §4.4.3, §5.3. Imminent threats quá hiếm (5 trong 128) nên không có claim nào về cảnh báo imminent trên đường thật.

## Slide 14. Fail case 2: why the candidate fixes failed (2C)
**On slide:**
- Range persistence and miss distance (largest removal): lose 23 to 32 of 87 valid threats
- S9 (kinematic oncoming-left gate): noisy range slope at 18 to 20 km/h; 2 valid threats lost in the test
- S10 and S11 (viewpoint, expansion): genuine oncoming threats are also front-view cars on the left; loss-free only where almost nothing is removed
- Lane fine-tune (56a, 57): +1.56 points of ego-pair match against +10 asked (the gate was underpowered: one frame = 1.56 points); CARLA false only 50 to 46
- ETTC: A73 false level-1 56.46 to 67.88 per hour against a limit of 28.83; CAMP: audible invalid 38.65 and 77.29 per hour against 10.72
- Brake-light classifier: F1 0.6074 (CARLA) and 0.2105 (A73) against 0.90 and 0.80
**Visual:** Table C.4.13 selected rows; `charts/fig_tradeoff.png`.
**Notes (VN):** Các nhóm fail có lý do khác nhau, và báo cáo chỉ giải thích một phần. Luật động học như S9 bị nhiễu đúng lúc onset (một threat thật ở 28.6 m với TTC 1.2 s), nên loại xe ngược chiều thì cũng loại cả threat thật. Cổng viewpoint fail vì threat thật cũng là xe nhìn từ phía trước ở bên trái. Fine-tune mô hình làn chỉ cải thiện 1.56 điểm so với 10 điểm yêu cầu, và gate này nhạy kém: một frame bằng 1.56 điểm. ETTC và CAMP làm false rate vượt xa giới hạn.
**If asked:** Table C.4.13, §4.3.3. "Noisiest at onset" được minh họa bằng một ví dụ trong amendment 45, chưa có phân tích đo lường riêng.

## Slide 15. Fail case 3: qualitative failures on the real drive (V)
**On slide:**
- Frames (b) and (c): level 1 warnings labelled invalid by the owner
- Left: a level 1 warning labelled valid with a threat developed
- Faces and licence plates blurred (EgoBlur)
**Visual:** `media/fig_qualitative.jpg` (Figure 1.2: (a) valid, (b) and (c) invalid; frames selected for illustration, not measured data). No clip on this slide: the clips are not labelled.
**Notes (VN):** Hình (a) là một cảnh báo level 1 mà owner gán là đúng và có threat phát triển; (b) và (c) là cảnh báo level 1 mà owner gán là sai. Báo cáo không nêu nguyên nhân riêng cho hai frame này; ở mức tổng thể, §4.3.2 cho biết phần lớn cảnh báo sai là xe làn khác nằm trong đa giác làn của xe mình. Đây là các frame chọn minh họa, không phải số đo.
**If asked:** §1.2 (Figure 1.2), §4.3.2. Ảnh A73 chỉ xuất hiện sau khi đã làm mờ bằng EgoBlur (§3.6).

## Slide 16. Fail case 4: on-device tests that did not confirm (2C)
**On slide:**
- S12 A-B-B-A on the phone: parity passed (246 of 246 gate decisions identical) but the effect was not confirmed
- ByteTrack-style tracker (bt_k): lost the real onset at 560 s in both B runs; 5.72 against 8.53 Hz (frame rate confounded by heat)
- Hot phone: 9.80 and 5.17 Hz in thermal state MODERATE; the real warning at 560 s was lost in both runs (a marginal event: minimum TTC 2.77 s against 2.7 s)
- Raising the MODERATE step to 10 FPS (app_v10): 8.90 and 5.75 Hz, gate failed
- Why: in MODERATE the stack is compute bound at about 8 Hz; the phone throttles
**Visual:** `charts/fig_thermal.png` (Figure 5.2) and Table 5.4.
**Notes (VN):** Có ba loại thử nghiệm trên máy thật không xác nhận: S12, tracker ByteTrack-style, và chạy khi máy nóng. Khi máy ở trạng thái nhiệt MODERATE, pipeline bị giới hạn bởi tính toán ở khoảng 8 Hz và cảnh báo thật ở giây 560 bị mất ở cả hai lần chạy. Nâng ngưỡng FPS cho trạng thái này cũng không đạt gate.
**If asked:** §4.3.4, §3.3, §5.2. Các lần chạy dùng quạt làm mát chỉ cho thấy phần cứng khi mát; đó không phải thử nghiệm nhiệt có kiểm soát.

## Slide 17. What the failures teach (B)
**On slide:**
- Perception meets its accuracy gates on public benchmarks (parity, line-type, lane-change and fidelity gates failed), yet the shipped pipeline warns falsely about 27 times per hour on the test segments
- Lead selection is a measured lever (Section 4.5.4), but the roles of detector, tracker and range could not be separated
- A naive box-scale TTC baseline had fewer invalid onsets: the warning chain is not shown to help on this drive; the three components it lacks were removed together
- Easy-to-see failures were kept in the report as evidence of what does not work
**Notes (VN):** Bài học chính: mô hình đạt gate trên benchmark công khai không đủ để có cảnh báo tốt trên đường thật. Nhóm không kết luận "lỗi nằm ở detector" hay "lỗi nằm ở chọn lead" một cách tuyệt đối, vì ablation chỉ thay đổi một yếu tố (luật chọn lead) và vẫn lẫn detector, tracker, range.
**If asked:** §6.2.

# Comparison and deployment

## Slide 18. RQ3: how the comparison was set up (F)
**On slide:**
- Six open-source projects (eight system rows over two tiers), our PC replay OURS_PC and OURS, on the same frames, calibration and scorer
- Tier A: each project with its own models and warning rule; tier B: its detections and range through our warning rule
- openpilot and flowpilot: tier B only (its own FCW was not exercised: openpilot was engaged)
- Disclosed advantages for OURS: tuned on this drive (detector and lane student fine-tuned on A73 frames; S12 selected on the test segments); most OURS onsets were labelled in earlier sessions not blind to the system
**Visual:** Table 2.2 (the open-source systems and their tiers).
**Notes (VN):** Công bằng của phép so sánh có giới hạn và nhóm nêu rõ: OURS được thích nghi với drive này còn các hệ khác thì không; phần lớn nhãn của OURS được gán trong các phiên không blind. Ngược lại, các hệ khác có lợi thế sân nhà ở dữ liệu của chính họ, ví dụ Lyne trên đường Ấn Độ.
**If asked:** §4.5.1, §4.5.6.

## Slide 19. RQ3 result: most valid-threat onsets, but also many false warnings (F)
**On slide:**
- OURS: 26.9 false level-1 per hour (95 % Poisson CI 21.3 to 33.5), 97 valid-threat onsets
- OP 1.1 per hour (16 valid-threat onsets), FP 4.1 (25): few warnings of both kinds
- OURS has more false warnings than OP, FP, LYNE, VCA, SDI and VCA_A (six of nine other rows, paired bootstrap excluding 0)
- No measurable difference from OURS_PC, LYNE_A, OADAS_A, PHONE_OURS and LYNE_PHONE
- Against LYNE, SDI, VCA_A and PHONE_NAIVE the valid-threat difference is not measurable, so the trade-off reading holds only against OP, FP, OURS_PC, LYNE_A and OADAS_A; the VCA and PHONE_NAIVE claims are borderline
**Visual:** `charts/fig_a75_scatter.png` (Figure 4.5.2) and Table 4.5.2.
**Notes (VN):** Đây là một đánh đổi chứ không phải bảng xếp hạng, và chỉ đúng với một số cặp: OP và FP cảnh báo ít nên ít sai và ít valid-threat onset; OURS nhiều hơn cả hai. Với LYNE, SDI, VCA_A và PHONE_NAIVE, khác biệt về valid-threat onset không đo được, nên không thể nói OURS được lợi thế gì đổi lại. 97 là số onset chứ không phải recall.
**If asked:** §4.5.3. Không dùng "OURS tốt hơn" hay "tệ hơn"; luôn nói "đánh đổi".

## Slide 20. Clips: tier A, six systems side by side (V)
**On slide:** (no text beyond the caption)
- Caption: tier A, native models and warning rules. Box colour: white level 0, orange level 1, red level 2. Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip; verdicts come from Tables 4.5.2 and 4.5.3.
**Visual:** clip `pc_native_20261004_082052_0401_blur_busy.mp4` (6 systems, 16 s) then `pc_native_20261004_082052_0090_blur_quiet.mp4` (no system warning).
**Notes (VN):** Sáu panel là sáu hệ chạy cùng đoạn video. Cửa sổ "bận" là cửa sổ có nhiều hệ cảnh báo nhất theo quy tắc cố định; cửa sổ "yên tĩnh" là cửa sổ không hệ nào cảnh báo, chỉ để so sánh hình ảnh. Clip không gán nhãn đúng/sai nên không dùng để kết luận hệ nào tốt hơn. Clip vẽ lại từ log của từng hệ, không chạy lại detector.
**If asked:** README của `a75_sbs`: "không dùng clip để kết luận hệ nào tốt hơn"; kết luận lấy từ bảng metric đã gán nhãn (§4.5.3).

## Slide 21. Clips: tier B, same warning rule, different perception (V)
**On slide:** Caption: tier B, OURS_PC, LYNE_B, VCA_B, SDI_B all through our warning rule. Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip.
**Visual:** `pc_tierB_same_rule_20261004_082052_0000_blur_busy.mp4` then `pc_tierB_same_rule_20261004_082052_0095_blur_quiet.mp4`.
**Notes (VN):** Cùng luật cảnh báo nhưng perception khác. Nếu các panel cảnh báo khác nhau thì khác biệt đến từ detection và khoảng cách, không đến từ luật cảnh báo. Đây chính là mục đích của tier B.
**If asked:** §4.5.1.

## Slide 22. RQ3: a naive baseline has fewer invalid onsets, but not fewer problems (F)
**On slide:**
- Same phone, same six segments: PHONE_OURS 30.0 (pessimistic; estimate 28.9) against PHONE_NAIVE 14.7 invalid-labelled onsets per hour (paired difference 15.3, 95 % CI 4.06 to 29.46)
- Valid-threat onsets 69 against 63
- But NAIVE has more nuisance onsets (17.8 against 1.4 per hour) and lower strict precision (0.48 against 0.56)
- NAIVE lacks ekf_h, on40 and S12 together, so none of them is isolated
**Visual:** Table 4.5.2 (phone block); clip below.
**Notes (VN):** Đây là kết quả bất tiện cho hệ của nhóm và được nêu thẳng. Baseline đơn giản dùng tỉ lệ kích thước box có ít onset bị gán sai hơn, nhưng lại có nhiều onset phiền toái (nuisance) hơn và precision nghiêm ngặt thấp hơn. Vì bỏ cả ba thành phần cùng lúc nên không kết luận thành phần nào có hại.
**If asked:** §4.5.3. Chạy có quạt, 13.50 và 13.51 FPS: hai nhánh cùng tốc độ.

## Slide 23. Clips: OURS, NAIVE and LYNE on the phone (V)
**On slide:** Caption: A73 phone runs of the three systems. Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip; verdicts come from Table 4.5.2.
**Visual:** `phone_vs_phone_20261004_082052_0055_blur_busy.mp4` then `phone_vs_phone_20261004_082052_0100_blur_quiet.mp4`.
**Notes (VN):** Ba panel là OURS, NAIVE và LYNE chạy trên chính điện thoại. Clip chỉ để hình dung ba hệ cảnh báo khác nhau thế nào về thời điểm và mức; clip không gán nhãn đúng/sai, không thay thế bảng số.
**If asked:** §4.5.3, README clip.

## Slide 24. Ablation: changing the lead-selection rule (F)
**On slide:**
- OURS 26.9 to V1 (corridor lead on the phone runs) 17.5 false level-1 per hour; difference 9.4 [3.0, 17.4]
- The same change lowers valid-threat onsets from 97 to 53 (difference 44, CI 15 to 80)
- On the PC path (V2) the effect is −3.0 per hour, CI −9.9 to 3.4, not measurable; the effects do not add up across the two paths
- Detector, tracker and range were varied together and cannot be separated
**Visual:** `charts/fig_a76_2x2.png` (Figure 4.5.3).
**Notes (VN):** Đổi duy nhất luật chọn lead làm giảm false warning 9.4 mỗi giờ trên đường chạy điện thoại, nhưng cũng giảm valid-threat onset từ 97 xuống 53. Hiệu ứng không cộng dồn trên đường chạy PC. Nghĩa là luật chọn lead là đòn bẩy đo được nhưng có giá, và chưa thể nói gì về riêng detector.
**If asked:** §4.5.4.

## Slide 25. RQ4: runs in real time when cool, not when hot (F)
**On slide:**
- Optimisation ladder: from CLRNet on the CPU (5.24 Hz) to the shipped stack
- Cool phone: 12.64 and 12.20 Hz in two runs; with a fan both arms about 13.5 Hz
- Hot phone: 9.80 and 5.17 Hz in thermal state MODERATE; the gate (10 Hz) fails
- TTC error on the phone 0.63 s (PC-to-phone scorer; 0.60 s on the KITTI replay of Table 4.2.4); lane G3 0.943 and 0.951 against the PC
- The 15 Hz target (T15) is not met either
**Visual:** `charts/fig_fps_ladder.png` (Figure 5.1) and `charts/fig_thermal.png`.
**Notes (VN):** Pipeline đạt mục tiêu 10 Hz khi máy mát, không đạt khi máy nóng. Bằng chứng ở mức trung bình: ít lần chạy, một điện thoại, thử nghiệm quạt không phải thử nghiệm nhiệt có kiểm soát.
**If asked:** §5.2, Table 5.3 and 5.4.

## Slide 26. The app on the phone (V)
**On slide:** Caption: replay of 120 s of segment 20261004_082052 on the Android prototype (demo, not measured data). Level 1 = TTC ≤ 2.7 s; level 2 = TTC ≤ 1.5 s. Faces and plates blurred.
**Visual:** `media/fig_app_storyboard.jpg` (Figure 5.4); optional: `demo_v2` screen recording only after blur.
**Notes (VN):** Đây là bản demo đã chọn lọc, không phải số đo. Mức khẩn (level 2) chưa đạt gate của amendment 64, và ứng dụng ghi rõ điều đó ở chân trang: đây là prototype nghiên cứu, không phải hệ an toàn.
**If asked:** §5.4 và §4.4.3.

# Validity, ethics and conclusions

## Slide 27. Threats to validity (B)
**On slide:**
- Data: one driver, one phone, one city, daytime; 2.98 h of test; no hold-out
- Selection: S12 selected on reused segments; LOSO covers only the choice of margin m
- Labels: threat flag depends on the labeller (kappa 0.070); kappa 0.990 is a review concordance, not independent agreement
- Comparison: re-implemented ports; home advantages; OURS adapted to this drive
- Reproducibility: phone runs record model hashes, not an app commit
**Notes (VN):** Những giới hạn này được nói trước khi hội đồng hỏi. Kappa 0.990 không phải độ đồng thuận độc lập vì owner đã nhìn nhãn của người thứ hai; kappa 0.070 cho thấy cờ threat phụ thuộc người gán nhãn.
**If asked:** §6.3, §3.4.

## Slide 28. Data protection and ethics (B)
**On slide:**
- The driver is an author who agreed to the recording; no passenger data
- Second dashcam: the group's own device
- Faces and plates blurred with EgoBlur before frames left the labelling PC; audit of 50 frames; blur recall not measured
- Raw video kept in a private group Drive until grading; no ethics review was sought
- Released: labels, onset tables, score files, evaluation code, weight hashes; weights on request. Not released: raw video, GPS/IMU logs
**Notes (VN):** Người lái là thành viên nhóm. Người đi đường khác không thể xin đồng ý nên mặt và biển số được làm mờ. Nhóm không công bố video thô.
**If asked:** §3.6, Appendix E (Table E.1).

## Slide 29. Answers to the four questions (2C)
**On slide:**
- RQ1: oncoming or adjacent vehicles in the ego-lane polygon cause most false warnings; only S12 passed a zero-loss gate on the test segments (a hypothesis); targets not met
- RQ2: the 1.5 s audible rule loses 1.4 s and perception 0.6 s; closed-loop 22 of 22 only for a 3.5 s PC rule
- RQ3: a trade-off, not a ranking: 97 valid-threat onsets at 26.9 false per hour
- RQ4: 10 Hz when cool (12.64, 12.20 Hz), not when hot (9.80, 5.17 Hz)
**Visual:** Table 6.1.
**Notes (VN):** Bốn câu trả lời kèm mức bằng chứng. RQ1 yếu đến trung bình, RQ2 trung bình, RQ3 trung bình đến yếu, RQ4 trung bình. Mọi kết luận bị giới hạn bởi một tài xế, một thành phố và khoảng 4,3 giờ dữ liệu.
**If asked:** Table 6.1, §6.1.

## Slide 30. Future work and what we do not claim (B)
**On slide:**
- A new drive day (another driver and phone) scored once under the rules registered here
- A lane or lead model trained with explicit opposite-carriageway labels
- Raw detection logging on the phone to separate detector and tracker
- A second labeller for the threat flag with a written guideline
- Not claimed: safety, imminent-collision warning on real roads, generalisation beyond one city
**Notes (VN):** Bước tiếp theo quan trọng nhất là một drive mới để kiểm tra S12 ngoài mẫu. Nhóm không claim an toàn và không claim cảnh báo va chạm sắp xảy ra trên đường thật.
**If asked:** §6.4, §1.6.

## Slide 31. Thank you, questions (T)
**On slide:** Thank you. Questions. Backup slides follow.

---

# Backup deck (open when asked)

## B1. One system, three counts: 26.2, 24.2 and 26.9
- S0 (no map gate): 78 invalid, 26.21 per hour, 87 valid threats (addendum 58)
- S12: 72 invalid, 24.20 per hour
- OURS (comparison row): addendum 75a gap-filled onset count, all owner labels, PC mirror of the app: 80 invalid, 26.9 per hour, 97 valid-threat onsets
- The counting convention moves the rate by 0.7 to 2.7 per hour, as large as the S12 effect (2.0): do not compare Section 4.3 and 4.5 rates
**Notes (VN):** Ba con số này đến từ cách đếm khác nhau, không phải ba hệ khác nhau. Đừng so sánh chéo.
**If asked:** §4.5.3 (đoạn đối chiếu), Appendix D.

## B2. Statistics: what the intervals do and do not assume
- Paired segment bootstrap (10,000 resamples, seed 74 or 75); Poisson intervals assume independent onsets, which they are not
- 11 test segments (6 for phone arms): coverage of the percentile bootstrap is limited
- "borderline" = bound within 1.5 per hour of 0 (a descriptive label added in writing, not part of the registered rule)
- No correction for multiple comparisons; 12 pairwise comparisons in 4.5.3
**If asked:** §3.4, §4.5.3. Nhóm chưa có bảng per-segment của 6 removal S12.

## B3. Labels and agreement
- Owner is the final labeller; a second person labelled half; the owner reviewed it
- kappa 0.990 on valid versus invalid is review concordance; kappa 0.070 on threat developed (owner 71 of 484 clusters, second labeller 3)
- Every valid-threat figure uses the owner's definition
**If asked:** §3.4, §4.5.1, §6.3.

## B4. Bias favouring OURS
- Detector and lane student fine-tuned on frames of this drive (fold-wise, Section 3.3); others not
- S12 margin selected by LOSO on the same 11 segments
- Most OURS onsets labelled in earlier, non-blind sessions (only 17 clusters of OURS onsets are new in the blind pages)
**If asked:** §4.5.6. Chưa có bản gán nhãn lại blind để đo mức thiên lệch.

## B5. Why openpilot and flowpilot score so low
- Tier B rates (1.1 and 4.1 per hour) = their lead detections through our warning rule
- openpilot was engaged in the recordings; whether its own FCW is suppressed in that state was not verified
- Their low false rate goes with few warnings (16 and 25 valid-threat onsets)
**If asked:** §4.5.2, §4.5.6.

## B6. PC-to-phone false-warning gap (attribution v28)
- Step 0 PC D1 on PNG 0.585; step 1 PC D-d 0.935; step 2 H.264 clips 1.052; step 3 phone detections with ByteTrack 1.403; step 4 SimpleTracker 1.637 (per minute, KITTI 16 clips)
- Same weights on the phone give about 45 % more box jitter; phone and PC boxes IoU p50 0.857
**Visual:** `charts/fig_gap.png`.
**If asked:** §5.3.

## B7. Lane model: parity and lane change
- First fp16 GPU export: F1 0.7687, strict parity 0.9033 (gate 0.95), failed
- Shipped QDQ u16 per-channel HTP export: F1 0.7685, parity 0.953
- Line type 0.946 and lane change 0.94 against 0.95: not met
**If asked:** Table 4.2.5, Table 5.1.

## B8. Closed-loop CARLA
- 22 of 22 rear-end collisions avoided (Wilson lower bound 0.846) with a 3.5 s PC rule, not the app's 2.7 s and 1.5 s rule
- Capture repeated after a failed first run caused by a capture defect; rule R30 chosen post hoc
- Simulation: bounds what the pipeline can do; does not validate it as a collision-avoidance product
**Visual:** `charts/fig_carla.png`.
**If asked:** §4.4.4.

## B9. NHTSA-style trials and warning-time loss
- 0 of 7 trials passed the audible level in each scenario (expected from the 1.5 s threshold)
- Median loss of warning time: rule 1.4 s, perception 0.6 s (1.0 s for two-wheelers)
**Visual:** `charts/fig_ncap.png`.
**If asked:** §4.4.1. "Components are medians and do not sum."

## B10. Imminent tier: details
- Four gates: caught 1 of 1; audible false 9.75 per hour [6.53, 14.00] below 13.1; median TTC 0.90 s against ≥ 1.0 s (fail); kappa 0.0 (fail, one imminent threat in the retest)
- Both tiers ship with the failed gate disclosed in the app footer
**If asked:** §4.4.3.

## B11. Reproducibility
- Table E.1 (released/withheld) and Table E.2 (seeds): lane 17 chosen of three; detector D-d seed 17 (single seed); bootstrap seeds 74, 75
- Phone runs record model hashes, not an app commit
- Re-run: `python scripts/ext75/ch4c_tables.py` from the released score files
**If asked:** Appendix E.

## B12. Related work in one slide
- Lane: SCNN, RESA, UFLD/UFLDv2, LaneATT, CLRNet; detection: YOLO family; tracking: SORT, ByteTrack, BoT-SORT
- Monocular range and TTC: Dagan et al., Stein et al., DisNet, DistFormer; human factors of false alarms: Breznitz, Bliss and Acton
- No study found reporting false warnings per hour for a phone-only pipeline (not a systematic search)
**If asked:** §2.1 to 2.6.

## B13. Clips: OURS_PC against OURS_PHONE
- Visual: `ourspc_vs_oursphone_20261004_082052_0000_blur_busy.mp4` then the quiet window
- Same shipped rules through two perception paths; why 26.9 and 19.1 per hour differ (Section 4.5.3)
- Illustrative: windows chosen by number of warnings
**If asked:** §4.5.4 (đoạn "Why OURS (26.9) and OURS_PC (19.1) differ").

## B14. Summary table of numbers to remember
- 4.31 h A73: 1.33 h dev, 2.98 h test; 87 valid threats; 76 amendments; 43 candidate rows
- S12: +6, 6 of 78, 0 of 87; 26.2 to 24.2 per hour; −2.02 [−3.84, −0.42]
- OURS 26.9 per hour, 97 onsets; OP 1.1; FP 4.1; naive 14.7 against 30.0
- Cool 12.64 and 12.20 Hz; hot 9.80 and 5.17 Hz
