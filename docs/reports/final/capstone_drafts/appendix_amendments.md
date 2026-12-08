# Appendix A. Register of registered experiments

An amendment is a numbered protocol entry and a lettered addendum is attached to its parent entry; entries may record prospective rules, descriptive analyses or decisions made after results were inspected, so an entry number does not establish that a rule preceded scoring, and the internal dates are not independently attested [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1]. Verdict words are the recorded ones: PASS, FAIL, NOT PASS, NOT ADOPTED, NEGATIVE, withdrawn; "descriptive" means no gate. Lettered addenda sit in their parent row. Two keys are absent: no amendment_39 parent key, no amendment_40. The register covers amendments 1 to 76 and was written between 2026-11-12 (amendment 1) and 2026-11-26 (amendment 76); amendments 59 to 76, which hold the map gate, the comparison and the ablation, date from 2026-11-25 and 2026-11-26.

| Key | Date | Question and registered gate | Result and verdict |
|---|---|---|---|
| 1 (+1b-1g) | 2026-11-12 | Raise phone throughput; the original entry states a goal of at least 10 Hz TTC updates (the Chapter 5 T10 verdict uses processed frames per second, not fresh TTC updates); winner must pass every gate. | Detector at 3.3 Hz gives no TTC; QNN lane GO; F5 448x800 dropped. No parent verdict. |
| 2 | 2026-11-14 | Lane-event G3 cannot separate lane quality; gates T10, L3, R1, G5. | Reported later: far-end jumps 19.6 % to 11.0 % (left). No verdict recorded. |
| 3 | 2026-11-14 | Student lane replaces CLRNet only if G3_frame >= F0L - 0.05, 3/3 runs. | No result field. No verdict recorded. |
| 4 (+4b-4d) | 2026-11-19 | Jagged lanes, lag, box flicker; lead switches -50 %, p95 warn delay <= 200 ms. | S1: switches 27.0 to 9.7 /min, but delay 239 ms. FAIL (S1). |
| 5 (+5b,5c) | 2026-11-19 | Demo readiness: labelled false <= 2 per 10 min, cut-in recall >= 0.8. | F18: 6-10 onsets per run on oncoming targets at 52-60 m. F18 not default. |
| 6 (+6b-6d) | 2026-11-20 | Fix jagged lanes, missed warning; KITTI F1 >= 0.45, false <= 4 /min. | T1: recall 0.07 to 0.49, false 2.2 to 13.9 /min. FAIL (T1, F22). |
| 7 (+7b) | 2026-11-20 | Oncoming false warning at 325 s; P1 lane extension, H1 horizon, VN gates. | P1 passes registered 6c runs, not the F16_r1 run. No verdict recorded. |
| 8 | 2026-11-20 | Jagged phone lanes: lane_every_max 5, HUD vanishing-point refit. | Folded into amendment 9 as S6; campaign stopped before any result. No result. |
| 9 | 2026-11-20 | Screen rate combinations S0-S6; rank real warned, no false, TTC agreement. | S0 ranked 1; fixed detector schedules lost the real 560 s onset. Descriptive. |
| 10 | 2026-11-20 | Confirm best C vs S0 over 20 min: battery <= 40 C, real >= S0, false <= S0. | No result field; S7 is the base of amendment 12. No verdict recorded. |
| 11 | 2026-11-20 | Lead closer to PC, fewer false warnings; rules A1, A2, L1, L2, ABBA. | No result field. No verdict recorded. |
| 12 (+12c,12d) | 2026-11-21 | HTP power, on40e, lane distillation D1; offline G3 >= 0.8727. | D1 G3 0.8597: PASS_conditional offline; phone false 1 to 5. NOT PASS on phone. |
| 13 (+13b) | 2026-11-21 | Fix D1 on occluded scenes (D2, D3, D1H); G3 >= 0.8727, CULane F1 >= 0.758571. | No result field; a13d2 named lane default in amendment 16. No verdict recorded. |
| 14 | 2026-11-21 | Integrate v13 depth and TTC (T3, D5, L1) into the app; PC, phone, ABBA gates. | No result field. No verdict recorded. |
| 15 | 2026-11-22 | TTC rules R0-R3 on PC KITTI, A73 replay and phone KITTI gates. | No result field; amendment 16 reports false 2.69 to 1.64 /min with on40. No verdict recorded. |
| 16 | 2026-11-22 | App without extras must run the measured stack; ABBA S0 vs S7 (amendment-10 rules). | No result field; amendment 19 names S0 the default. No verdict recorded. |
| 17 | 2026-11-22 | VRU-only V1, V2, V3; false <= 1.0 /min or -25 %, recall >= 0.70. | V1 rejected on a base that under-recalled the app (0.636 vs 0.709). FAIL. |
| 18 | 2026-11-22 | Thermal policy app_v10: every B run >= 10 Hz, real onset kept. | MODERATE stays compute bound near 8 Hz; B2 in SEVERE 47 % of run. FAIL. |
| 19 | 2026-11-22 | Cut 1.637 /min KITTI false: false <= 1.0 /min or -25 %, recall >= 0.70. | U1 with z = 1.0 failed; P_vru3 no result recorded. FAIL (U1). |
| 20 | 2026-11-22 | Thermal policy app_v11: detector every 2nd frame when hot. | Withdrawn before any run: 0.25 s gaps would re-initialise EKF-h. Withdrawn. |
| 21 | 2026-11-22 | U1 with smaller z chosen on KITTI dev; confirm on 16 clips (amendment-19 gate). | No result field. No result. |
| 22 | 2026-11-22 | replay_prefetch: frame Hz B >= A + 0.5, every B run >= 10 Hz. | Withdrawn: candidate already is the default. Withdrawn. |
| 23 | 2026-11-22 | Why phone loses precision to PC (H3); on40 post-filter, no gate. | PC + on40: false 1.326 /min equals phone; missed 0 vs 2. Descriptive. |
| 24 | 2026-11-22 | Box jitter vs EKF-h noise (H1); stop if sigma_e_phone <= 1.5 px. | sigma_e_phone 1.092 px <= 1.5: stopped, no replay. FAIL (rejected by stop rule). |
| 25 | 2026-11-22 | Lead geo_hold on phone KITTI (H2); false <= 1.0 /min or -25 %, recall >= 0.70. | False 1.637 /min unchanged; recall 0.709 to 0.827. FAIL. |
| 26 | 2026-11-22 | Lead geo_hold on A73, ABBA G7; amendment-10 rules (real >= A, false <= A). | Every gate passed: lead_agree 0.766 / 0.797, TTC MAE 0.978 / 0.890, false 0 / 0. PASS. |
| 27 | 2026-11-22 | Component ladder PC to phone on 16 KITTI clips; no gate. | L0 PC 0.935 /min, phone detector 1.403, phone default 1.637. Descriptive. |
| 28 | 2026-11-22 | Is SimpleTracker the cause of the phone gap? Re-track with ByteTrack, no gate. | 1.520 /min versus 1.637 on default detections (0.12 /min); 1.403 versus 1.637 on geo_hold detections (0.23 /min). Descriptive. |
| 29 | 2026-11-22 | ByteTrack-style tracker in app: P >= A + 0.03, false <= A; parity >= 99 %. | Parity 1.0000 on 10518 rows; dev contradicts gain; no phone run. No verdict recorded. |
| 30 | 2026-11-22 | Selection set KITTI dev + CARLA clips; data step, no gate. | CARLA sets packaged; FA 0.067 false /min, FCW recall 0.474. Descriptive. |
| 31 | 2026-11-22 | T1: phone tracker bt_k, box jitter, FCW; no gate. | Jitter 0.514 px; geo_hold 0.935 /min, R 0.789; dev 4.118 /min. Descriptive. |
| 32 (+32b,32c) | 2026-11-22 | Box smoothing M0-M4; 32b, 32c distillation: mAP50 >= 0.5726, jitter <= 0.797. | 32b jitter 0.969 FAIL; 32c mAP50 0.5344 < 0.5726 NOT PASS; 32 descriptive. |
| 33 | 2026-11-22 | Box smoothing x warning rule grid; confirm: false <= 1.0 /min or -25 %. | Confirmation 1.520 /min (-7 %), recall 0.682. FAIL (two gates). |
| 34 | 2026-11-23 | ABBA G8: tracker bt_k on new default; amendment-10 rules, frame Hz >= 0.95 x A. | Lost real 560 s onset; frame Hz 5.72 < 8.53. NOT PASS. |
| 35 | 2026-11-23 | Detector input 448x800 for hot runs; BDD val mAP50 >= 0.5673. | mAP50 0.5423 < 0.5673; ABBA G9 not run. FAIL (offline gate). |
| 36 | 2026-11-23 | PC FCW quality at 5 Hz vs 10 Hz; no gate. | D-d: 1.052 /min R 0.844 at 10 Hz; 0.585 R 0.745 at 5 Hz. Descriptive. |
| 37 | 2026-11-23 | FCW false-warning plan (steps 37-48): target <= 1 false onset /h, Poisson bound. | Protocol registration; audit found hysteresis hold is in seconds. No result. |
| 38 | 2026-11-23 | Ego speed and acceleration signals; no FCW number, IMU fallback if r < 0.6. | Windows changed to 60 s / 1.0 s before any number; r 0.69-0.93. Descriptive. |
| 39 (addenda 39c, 39d only) | 2026-11-23 | comma2k19 side benchmark and radar labels; never used for tuning. | 39c: 6.73 false onsets /h (CI 4.17-10.29); openpilot 0 FCW onsets. Descriptive. |
| 41 | 2026-11-23 | Suppressors S2-S5 one at a time; recall >= 0.70, confirm once on 16 sequences. | Only S2 selected: 0.585 /min but recall 0.344, missed 3/9. FAIL (none passes). |
| 42 (+42b) | 2026-11-23 | S6 standstill suppression; amendment-41 rule, confirm once on KITTI test. | 1.637 to 1.286 /min, recall unchanged; post-hoc CI95 [-0.979, 0.000]. PASS (point estimate). |
| 43 | 2026-11-23 | Review fixes: S6 r0 vs r10 on A73 dev; improvement only if CI upper < 0. | S6 removes 0 invalid, 1 valid threat; kappa 0.809 / 0.611. Descriptive. |
| 44 | 2026-11-23 | Does S3 do better under a braking-need label (comma2k19)? No selection. | S3 removes radar-true onsets faster than false ones; hard-brake recall 1/4 vs 2/4. Descriptive. |
| 45 | 2026-11-23 | Error analysis of 107 labelled A73 dev onsets; no fix selected. | 62 invalid of 107 onsets (1.0 h); 94 % oncoming or adjacent vehicles in ego polygon. Descriptive. |
| 46 | 2026-11-23 | CLRNet-R18 teacher lane excludes >= 50 % invalid, keeps >= 90 % valid threats. | Teacher-out 39 %, teacher-in 53 %; no teacher pair on half of frames. FAIL. |
| 47 | 2026-11-23 | Self-calibration and IMU path corridor: drop >= 30 % invalid, 0 valid threats. | Every point drops >= 12 valid threats. NOT PASS. |
| 48 | 2026-11-23 | Loop 48a-48d: drop >= 19 / 62 invalid, lose 0 / 36 valid threats; max 4 iterations. | Best 48c: 19 / 62 invalid, 1 / 36 threat lost. NOT PASS (loop stopped). |
| 49 | 2026-11-23 | S9 oncoming-left gate: 0 valid threat lost on dev and A73 test. | Dev 7 / 62 invalid, 0 valid; test lost 2 valid threats. FAIL (g3). |
| 50 | 2026-11-23 | ByteTrack association on labelled dev: 0 valid removed, >= 1 invalid removed. | bt removed 6 invalid / 5 valid threats; bt_k 8 / 10. FAIL. |
| 51 (+51a-51c) | 2026-11-24 | S10 viewpoint gate; 0 valid threat dropped on dev (amendment-49 rule). | 51b loses 2-3 valid threats at every p; 51c still 1-3. NOT PASS. |
| 52 | 2026-11-24 | S11 expansion ratio + viewpoint + not converging; amendment-49 rule. | Only rho >= 3.0 loss-free, drops 1 / 62 invalid; hits a test threat. NOT ADOPTED. |
| 53 | 2026-11-24 | CARLA: radar vs camera-only; false /h -50 % with threat miss <= 1 %. | False /h -43 %, miss 81 %; bottleneck is in-path selection. FAIL. |
| 54 (+54b) | 2026-11-24 | CARLA with CLRNet lanes; a camera gate removes >= 50 % false onsets, no extra misses. | G1 PASS (10 of 19); G2 FAIL for S9, S10, S11, radar. FAIL (G2). |
| 55 | 2026-11-24 | S10v2 fine-tuned on 480 owner crops; mean front precision >= 0.90. | Precision 0.274 (old 0.190). FAIL (gate A). |
| 56 (+56a,56b) | 2026-11-24 | Lane-model fix; step 0: painted line under >= 50 % invalid; 56a: G3 >= 0.8727. | Step 0 74 % PASS; CARLA student 267 false onsets vs 20; 56a +1.56 points FAIL. |
| 57 | 2026-11-24 | Retrain lane student; early stop: CARLA false -50 %, owner val, G3 / CULane. | (a) ratio 0.92; (b), (c) pass. FAIL (a). |
| 58 (+58c) | 2026-11-25 | openpilot comparison, phone latency, official S0 count; descriptive. | openpilot 0 FCW onsets; HTP p50 10.08 ms, lane 18.73 ms, detector 71.91 ms. Descriptive. |
| 59 (+59a-59c) | 2026-11-25 | S12 OSM gate, S13, S14, L57; LOSO invalid removed - 10 x valid lost > 0. | S12 LOSO PASS (26.2 to 24.2 /h, 0 / 87 lost); ABBA FAIL; others FAIL. |
| 60 | 2026-11-25 | Is lateral speed dominated by ego yaw (E1)? Median <= 0.5 m/s and -25 %. | AUC raw 0.789, comp 0.782; median 0.22 to 0.225 m/s. NEGATIVE. |
| 61 | 2026-11-25 | S15 young-and-far track gate: 0 valid lost, >= 10 invalid removed. | Every grid point loses the same 2 valid threats. FAIL (stage 1). |
| 62 | 2026-11-25 | KLT lateral motion: AUC +0.05, coverage >= 50 / 62, median <= 0.5 m/s. | AUC 0.853 vs 0.667, coverage 62 / 62, median 0.447 m/s. PASS (GO to step 2). |
| 63 | 2026-11-25 | S16 direction-aware miss-distance gate: 0 valid removed, >= 10 invalid removed. | Every half-width removes >= 13 of 36 valid threats. FAIL (stage 1). |
| 64 | 2026-11-25 | Advisory vs imminent tiers; LOSO: audible invalid <= 13.1 /h, median TTC >= 1.0 s, kappa >= 0.6. | 9.75 /h, 1 / 1 imminent; TTC 0.90 s; kappa 0.0. FAIL (c3, c4). |
| 65 (+65a-65c) | 2026-11-25 | CARLA: can the audible tier warn in time? G1 lead >= 1.2 s in >= 80 %. | G1 / G2 / G3 0 / 123 on PC; phone 0 / 123. FAIL. |
| 66 | 2026-11-25 | 66b horizon fix; 66a ETTC: CARLA G1 / G2 +0.15, A73 false <= 1.10 x S0. | 66b still 0 / 123; 66a A73 invalid 67.88 /h (limit 28.83). FAIL (66a). |
| 67 | 2026-11-25 | CAMP inverse-TTC imminent model: CARLA G1 +0.15, A73 audible invalid <= 10.72 /h. | CARLA +0.08; A73 audible 38.65 / 77.29 /h. FAIL. |
| 68 (+68a) | 2026-11-25 | Improve S12 with earlier fixes + calibrated corridor; LOSO score > 0. | Every arm fails, unlabelled onsets neutral; CARLA identical to 66b. FAIL (all arms). |
| 69 (+69a-69d) | 2026-11-25 | Four signals: OSM, driver reacting, headway, brake light; LOSO, A73 <= 6 /h. | 69a / 69b FAIL; 69c CARLA 0 / 24; 69d F1 0.6074, 0.2105. FAIL (all four). |
| 70 | 2026-11-26 | Tailgating tier at 0.8 s headway; G_A73 <= 8 /h, G_tailgate >= 0.8. | 3.00 /h PASS; 26 / 36 = 0.722; 0 / 24 PASS. FAIL (G_tailgate); shipped visual-only. |
| 71 | 2026-11-26 | NHTSA FCW scenarios in CARLA; >= 5 / 7 trials with TTC >= NHTSA line. | LVS 0 / 7, LVM 0 / 7, LVD 0 / 7. FAIL. |
| 72 | 2026-11-26 | Where is warning time lost? Oracle ladder; d_rule largest, CIs exclude 0. | Median d_rule 1.4 s, d_perc 0.6 s, d_est 0.0 s. PASS (H72 SUPPORTED). |
| stats_plan_v1 | 2026-11-26 | Re-analysis of A73 test with no new tuning; no gate. | S12 minus S0 false level >= 1: -2.02 /h (95 % [-3.84, -0.42]); 0 threats lost. Descriptive. |
| 73 | 2026-11-26 | Rider height prior: G1 CARLA range bias <= 0.10, G2 no harm on A73. | H_rider 1.504 m; G1 PASS; G2 lost 1 valid threat. FAIL (G2). |
| 74 (+74a) | 2026-11-26 | Phone OURS vs NAIVE on A73 (6 segments): claim if paired CI excludes 0, both countings. | Under pessimistic counting, PHONE_OURS and PHONE_NAIVE produced 30.0 and 14.7 invalid onsets per hour at level >= 1, respectively; the paired 95 % CI for PHONE_OURS minus PHONE_NAIVE was [4.06, 29.46] onsets per hour. Optimistic paired interval not reported; the registered verdict is not verifiable from the reported results. |
| 75 (+75a-75h) | 2026-11-26 | OURS vs 9 other rows (6 open-source projects and OURS_PC) on A73; claim only if paired bootstrap CI excludes 0. | OURS 26.9 /h, 97 caught; more false than 6 of 9. Descriptive; label-set dependent. |
| 76 (+76a) | 2026-11-26 | Which factor explains OURS 26.9 vs OURS_PC 19.1 /h? One-factor swap, no gate. | Corridor lead on phone tracks: 26.9 to 17.5 /h; geo_hold on PC tracks: 19.1 to 22.2. Descriptive. |
