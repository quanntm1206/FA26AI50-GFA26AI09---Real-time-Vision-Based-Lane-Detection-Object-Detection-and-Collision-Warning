# v12 part B: KITTI-only selection of the new ladder rungs

Runs: depth `outputs/20261114T043846Z_v12_select_depth`, tracking `outputs/20261114T044109Z_v12_select_track`, L2 CV `outputs/20261114T043224Z_v12_l2_cv`, L2 final `outputs/20261114T044810Z_v12_l2_final`. No KITTI Object val label, no B1-eval row and no nuScenes val data were read.
Population: KITTI Object 3DOP TRAIN, head population (df_exact>0, 6 classes, no truncation filter) with z_near>0.5: n=18868, 2599 dHash clusters, 5-fold cluster CV (seed 17), bootstrap over clusters (seed 17, 2000).
Detector = D1 (ONNX sha256 `c8572071ccf1db29`), class map {"car": "Car", "truck": "Truck", "bus": "Truck", "pedestrian": "Pedestrian", "rider": "Cyclist", "motorcycle": "Cyclist", "bicycle": "Cyclist"}; lanes = CLRNet-R18 (sha256 `a6f17c53c9da9046`).

## A. Depth ladder, out-of-fold, KITTI Object train (AbsRel, 95% cluster CI)

| rung | GT box, z_near | GT box, df_exact | D1 box, z_near | D1 box, df_exact | RMSE (GT box, z_near) | delta1 |
|---|---|---|---|---|---|---|
| D0 | 0.1354 [0.1263, 0.1445] | 0.1156 [0.1116, 0.1197] | 0.1736 [0.1624, 0.1859] | 0.1325 [0.1276, 0.1377] | 3.102 | 0.918 |
| D1 | 0.1377 [0.1285, 0.1472] | 0.1070 [0.1030, 0.1109] | 0.1848 [0.1726, 0.1980] | 0.1308 [0.1254, 0.1363] | 2.985 | 0.925 |
| D2 | 0.1391 [0.1300, 0.1483] | 0.1094 [0.1053, 0.1136] | 0.1795 [0.1677, 0.1922] | 0.1294 [0.1247, 0.1341] | 3.029 | 0.930 |
| D3 | 0.1391 [0.1300, 0.1485] | 0.1093 [0.1052, 0.1134] | 0.1798 [0.1682, 0.1925] | 0.1295 [0.1248, 0.1344] | 3.022 | 0.930 |
| D4 | 0.0986 [0.0939, 0.1031] | 0.0987 [0.0959, 0.1014] | 0.1288 [0.1222, 0.1357] | 0.1106 [0.1075, 0.1137] | 3.000 | 0.930 |

Paired AbsRel delta vs the previous rung (negative = better); D4-D2 added because D3 is not kept:

| pair | boxes | GT | n | d AbsRel [CI] | d RMSE [CI] |
|---|---|---|---|---|---|
| D1 - D0 | gt | z_near | 18868 | +0.0023 [+0.0011, +0.0034] | -0.117 [-0.177, -0.058] |
| D2 - D1 | gt | z_near | 18868 | +0.0013 [-0.0004, +0.0032] | +0.044 [-0.012, +0.103] |
| D3 - D2 | gt | z_near | 18868 | +0.0001 [-0.0008, +0.0013] | -0.007 [-0.040, +0.027] |
| D4 - D3 | gt | z_near | 18868 | -0.0406 [-0.0458, -0.0355] | -0.022 [-0.060, +0.016] |
| D4 - D2 | gt | z_near | 18868 | -0.0405 [-0.0458, -0.0354] | -0.029 [-0.042, -0.017] |
| D1 - D0 | gt | df_exact | 18868 | -0.0087 [-0.0096, -0.0078] | -0.366 [-0.421, -0.310] |
| D2 - D1 | gt | df_exact | 18868 | +0.0025 [+0.0011, +0.0038] | +0.121 [+0.058, +0.185] |
| D3 - D2 | gt | df_exact | 18868 | -0.0001 [-0.0008, +0.0005] | +0.000 [-0.031, +0.033] |
| D4 - D3 | gt | df_exact | 18868 | -0.0106 [-0.0132, -0.0080] | +0.029 [-0.008, +0.065] |
| D4 - D2 | gt | df_exact | 18868 | -0.0107 [-0.0132, -0.0083] | +0.029 [+0.018, +0.040] |
| D1 - D0 | yolo | z_near | 15827 | +0.0112 [+0.0094, +0.0133] | +0.338 [+0.189, +0.506] |
| D2 - D1 | yolo | z_near | 15827 | -0.0054 [-0.0081, -0.0019] | -0.227 [-0.312, -0.133] |
| D3 - D2 | yolo | z_near | 15827 | +0.0003 [-0.0006, +0.0019] | +0.022 [-0.017, +0.076] |
| D4 - D3 | yolo | z_near | 15827 | -0.0510 [-0.0578, -0.0448] | -0.079 [-0.135, -0.037] |
| D4 - D2 | yolo | z_near | 15827 | -0.0507 [-0.0573, -0.0445] | -0.057 [-0.070, -0.045] |
| D1 - D0 | yolo | df_exact | 15827 | -0.0017 [-0.0032, -0.0003] | +0.087 [-0.058, +0.249] |
| D2 - D1 | yolo | df_exact | 15827 | -0.0014 [-0.0035, +0.0009] | -0.159 [-0.248, -0.058] |
| D3 - D2 | yolo | df_exact | 15827 | +0.0001 [-0.0005, +0.0009] | +0.030 [-0.006, +0.073] |
| D4 - D3 | yolo | df_exact | 15827 | -0.0189 [-0.0220, -0.0160] | -0.038 [-0.082, +0.001] |
| D4 - D2 | yolo | df_exact | 15827 | -0.0187 [-0.0218, -0.0160] | -0.008 [-0.018, +0.003] |

Selected: D3 gate `raw_band25_65`; D3 beats D2 by more than the tie margin: **False** -> D4 horizon source `cy`. D4 config: `{"margin_px": 2.0, "infl_h": 1.0, "use_width": true, "infl_w": 3.0, "recal": true}`. Best geometric base for L2: **D4** ({"D2": 0.1391, "D3": 0.1391, "D4": 0.0986}).

### D3 lane horizon
Frames with a valid VP (both ego lanes, gate passed): 0.478; fallback to cy: frames 0.522, objects 0.515; failure reasons {"ok": 1774, "no_lanes": 1070, "missing_side": 863, "angle": 5}; median(VP row - cy) = 0.94 px.

| D3 gate | AbsRel z_near (D3, OOF) | frames with VP | robust std of VP row - cy (px) |
|---|---|---|---|
| raw_band25_65 | 0.1391 | 0.478 | 5.9 |
| biasc_band25_65 | 0.1395 | 0.478 | 5.9 |
| raw_band35_55 | 0.1392 | 0.475 | 5.8 |
| biasc_band35_55 | 0.1395 | 0.475 | 5.8 |

### D4 truncation
Boxes touching the border (margin 2.0 px): 0.121; top/bottom contact 0.059.
| rung | AbsRel z_near, touching | AbsRel z_near, clean |
|---|---|---|
| D0 | 0.6422 | 0.0657 |
| D1 | 0.6804 | 0.0631 |
| D2 | 0.6815 | 0.0644 |
| D3 | 0.6817 | 0.0645 |
| D4 | 0.3478 | 0.0643 |

D4 grid (AbsRel z_near, GT boxes):
| margin | infl_h | width | recal | AbsRel z_near | AbsRel df_exact |
|---|---|---|---|---|---|
| 2.0 | 1.0 | False | False | 0.1389 | 0.1094 |
| 2.0 | 3.0 | False | False | 0.1388 | 0.1094 |
| 2.0 | 10.0 | False | False | 0.1388 | 0.1094 |
| 2.0 | inf | False | False | 0.1388 | 0.1094 |
| 2.0 | 3.0 | True | False | 0.1380 | 0.1090 |
| 2.0 | inf | True | False | 0.1383 | 0.1106 |
| 2.0 | 1.0 | False | True | 0.1017 | 0.1017 |
| 2.0 | 1.0 | True | True | 0.0986 | 0.0987 |
| 5.0 | 1.0 | False | False | 0.1389 | 0.1094 |
| 5.0 | 3.0 | False | False | 0.1389 | 0.1093 |
| 5.0 | 10.0 | False | False | 0.1388 | 0.1093 |
| 5.0 | inf | False | False | 0.1388 | 0.1093 |
| 5.0 | 3.0 | True | False | 0.1385 | 0.1092 |
| 5.0 | inf | True | False | 0.1390 | 0.1112 |
| 5.0 | 1.0 | False | True | 0.1051 | 0.1014 |
| 5.0 | 1.0 | True | True | 0.1028 | 0.0992 |
| 10.0 | 1.0 | False | False | 0.1390 | 0.1094 |
| 10.0 | 3.0 | False | False | 0.1389 | 0.1093 |
| 10.0 | 10.0 | False | False | 0.1389 | 0.1093 |
| 10.0 | inf | False | False | 0.1389 | 0.1093 |
| 10.0 | 3.0 | True | False | 0.1385 | 0.1092 |
| 10.0 | inf | True | False | 0.1392 | 0.1113 |
| 10.0 | 1.0 | False | True | 0.1072 | 0.1018 |
| 10.0 | 1.0 | True | True | 0.1048 | 0.0996 |

## B. Tracking DEV (8 sequences, D1 ByteTrack tracks, GT = near face z of the matched GT rows)
Rows {"all": 5587, "clean": 3036, "tracks_all": 234, "tracks_clean": 151}; D3 window selected 15 frames.

| rung | rows | n | AbsRel | RMSE | delta1 |
|---|---|---|---|---|---|
| D0 | all | 5587 | 0.0941 | 3.154 | 0.905 |
| D1 | all | 5587 | 0.1120 | 4.217 | 0.895 |
| D2 | all | 5587 | 0.0938 | 3.437 | 0.927 |
| D3 | all | 5587 | 0.0943 | 3.404 | 0.929 |
| D4 | all | 5587 | 0.0907 | 3.411 | 0.934 |
| D0 | clean | 3036 | 0.1020 | 3.054 | 0.899 |
| D1 | clean | 3036 | 0.1208 | 3.708 | 0.887 |
| D2 | clean | 3036 | 0.1034 | 3.020 | 0.920 |
| D3 | clean | 3036 | 0.1070 | 3.158 | 0.920 |
| D4 | clean | 3036 | 0.0997 | 2.996 | 0.927 |
| D5 | all | 5587 | 0.0870 | 3.011 | 0.939 |
| D5 | clean | 3036 | 0.0953 | 2.448 | 0.936 |

Paired AbsRel delta (leakage-free tracks, bootstrap over tracks):

| pair | n | d AbsRel [CI] | d RMSE [CI] |
|---|---|---|---|
| D1-D0 | 3036 | +0.0188 [+0.0128, +0.0251] | +0.653 [-0.090, +1.504] |
| D2-D1 | 3036 | -0.0174 [-0.0224, -0.0122] | -0.688 [-1.197, -0.211] |
| D3-D2 | 3036 | +0.0036 [+0.0013, +0.0058] | +0.138 [-0.016, +0.275] |
| D4-D3 | 3036 | -0.0073 [-0.0101, -0.0044] | -0.162 [-0.329, +0.019] |
| D4-D2 | 3036 | -0.0038 [-0.0053, -0.0023] | -0.024 [-0.061, +0.013] |
| D5-D4 | 3036 | -0.0044 [-0.0100, -0.0003] | -0.548 [-1.427, +0.059] |

D5 selected: {"kappa": 0.3, "floor": 0.3, "abs_rel_clean": 0.09529107255663234, "abs_rel_all": 0.08703842764979693}

## C. L2 camera-invariant residual head (5-fold CV, GT boxes, base rung D4)

| method (AbsRel z_near) | clean | f0.7 | f1.4 | pitch+2deg | pitch-2deg | h0.8 | h1.2 |
|---|---|---|---|---|---|---|---|
| D2 | 0.1391 | 0.1344 | 0.1916 | 0.2156 | 0.1681 | 0.1594 | 0.1856 |
| base | 0.0986 | 0.1345 | 0.1247 | 0.1644 | 0.1737 | 0.1690 | 0.1223 |
| L1ref | 0.0577 | 0.0663 | 0.0809 | 0.1400 | 0.1048 | 0.0853 | 0.0832 |
| L2-norm | 0.0589 | 0.0706 | 0.0739 | 0.1285 | 0.1087 | 0.0963 | 0.0779 |
| L2-aug | 0.0670 | 0.0628 | 0.0714 | 0.0692 | 0.0668 | 0.0646 | 0.0666 |
| L2-aug-strong | 0.0800 | 0.0688 | 0.0856 | 0.0812 | 0.0706 | 0.0690 | 0.0792 |

Selection rule: min over the L2 configs of the mean over the stress conditions of pooled OOF AbsRel(z_near, GT boxes); robust scores {"L2-norm": 0.0878, "L2-aug": 0.0669, "L2-aug-strong": 0.0763}; selected **L2-aug**. GPU seconds (CV) 800.1.

| pair | condition | GT | n | d AbsRel [CI] |
|---|---|---|---|---|
| L2-aug-base | clean | z_near | 18868 | -0.0316 [-0.0360, -0.0271] |
| L2-aug-base | clean | df_exact | 18868 | -0.0064 [-0.0097, -0.0032] |
| L2-aug-base | f0.7 | z_near | 18868 | -0.0717 [-0.0792, -0.0639] |
| L2-aug-base | f0.7 | df_exact | 18868 | -0.0296 [-0.0342, -0.0250] |
| L2-aug-base | f1.4 | z_near | 18868 | -0.0533 [-0.0593, -0.0477] |
| L2-aug-base | f1.4 | df_exact | 18868 | -0.0230 [-0.0269, -0.0192] |
| L2-aug-base | pitch+2deg | z_near | 18868 | -0.0952 [-0.1023, -0.0881] |
| L2-aug-base | pitch+2deg | df_exact | 18868 | -0.0812 [-0.0873, -0.0754] |
| L2-aug-base | h0.8 | z_near | 18868 | -0.1044 [-0.1130, -0.0962] |
| L2-aug-base | h0.8 | df_exact | 18868 | -0.0387 [-0.0432, -0.0341] |
| L2-aug-L1ref | clean | z_near | 18868 | +0.0093 [+0.0072, +0.0116] |
| L2-aug-L1ref | clean | df_exact | 18868 | +0.0143 [+0.0126, +0.0160] |
| L2-aug-L1ref | f0.7 | z_near | 18868 | -0.0035 [-0.0056, -0.0011] |
| L2-aug-L1ref | f0.7 | df_exact | 18868 | +0.0009 [-0.0006, +0.0025] |
| L2-aug-L1ref | f1.4 | z_near | 18868 | -0.0095 [-0.0131, -0.0061] |
| L2-aug-L1ref | f1.4 | df_exact | 18868 | +0.0069 [+0.0042, +0.0099] |
| L2-aug-L1ref | pitch+2deg | z_near | 18868 | -0.0709 [-0.0756, -0.0659] |
| L2-aug-L1ref | pitch+2deg | df_exact | 18868 | -0.0740 [-0.0780, -0.0698] |
| L2-aug-L1ref | h0.8 | z_near | 18868 | -0.0208 [-0.0229, -0.0188] |
| L2-aug-L1ref | h0.8 | df_exact | 18868 | +0.0076 [+0.0063, +0.0088] |
| L1ref-D2 | clean | z_near | 18868 | -0.0814 [-0.0894, -0.0734] |
| L1ref-D2 | clean | df_exact | 18868 | -0.0315 [-0.0355, -0.0275] |
| L1ref-D2 | f0.7 | z_near | 18868 | -0.0681 [-0.0751, -0.0608] |
| L1ref-D2 | f0.7 | df_exact | 18868 | -0.0304 [-0.0342, -0.0263] |
| L1ref-D2 | f1.4 | z_near | 18868 | -0.1107 [-0.1223, -0.0994] |
| L1ref-D2 | f1.4 | df_exact | 18868 | -0.0544 [-0.0603, -0.0483] |
| L1ref-D2 | pitch+2deg | z_near | 18868 | -0.0755 [-0.0847, -0.0663] |
| L1ref-D2 | pitch+2deg | df_exact | 18868 | -0.0229 [-0.0274, -0.0181] |
| L1ref-D2 | h0.8 | z_near | 18868 | -0.0741 [-0.0817, -0.0668] |
| L1ref-D2 | h0.8 | df_exact | 18868 | -0.0399 [-0.0438, -0.0360] |
| L2-norm-base | clean | z_near | 18868 | -0.0397 [-0.0439, -0.0352] |
| L2-norm-base | clean | df_exact | 18868 | -0.0172 [-0.0205, -0.0140] |
| L2-norm-base | f0.7 | z_near | 18868 | -0.0638 [-0.0705, -0.0573] |
| L2-norm-base | f0.7 | df_exact | 18868 | -0.0314 [-0.0353, -0.0273] |
| L2-norm-base | f1.4 | z_near | 18868 | -0.0508 [-0.0565, -0.0453] |
| L2-norm-base | f1.4 | df_exact | 18868 | -0.0256 [-0.0295, -0.0215] |
| L2-norm-base | pitch+2deg | z_near | 18868 | -0.0358 [-0.0410, -0.0307] |
| L2-norm-base | pitch+2deg | df_exact | 18868 | -0.0140 [-0.0178, -0.0100] |
| L2-norm-base | h0.8 | z_near | 18868 | -0.0727 [-0.0800, -0.0659] |
| L2-norm-base | h0.8 | df_exact | 18868 | -0.0434 [-0.0473, -0.0392] |

Final (3 seeds, full train): GPU seconds 219.1, max VRAM 0.49 GB; CPU 1-thread latency per crop: fp32 1.397 ms, int8 backbone 0.802 ms (p95 0.960). int8 vs fp32 on train rows: {"n": 512, "mean_abs_r_diff": 0.014889843761920929, "abs_rel_fp32": 0.05313220141532671, "abs_rel_int8": 0.05479899555727924}.

## D. TTC on Tracking DEV (MiD x1e4, lower = better)

| method | MiD | n | onset delay s | false events/h |
|---|---|---|---|---|
| P0-box-ratio | 173.7 | 3963 | -0.10000000000000142 | 158.0 |
| LS5 | 110.0 | 3963 | 0.09999999999999964 | 39.5 |
| EKF-h | 93.5 | 3939 | 0.0 | 0.0 |
| T3_s4.0_f0.01_k1 | 72.3 | 3923 | 0.0 | 0.0 |

T3 selected `T3_s4.0_f0.01_k1` (rule satisfied: True); paired MiD T3 - EKF-h = -19.20 [-24.33, -14.11] (n=3922, tracks 212). KLT cue available for 0.619 of the track pairs.
T4 (HybridEKF, D4 depth) selected `H_k1.0_f0.03`; paired MiD vs EKF-h: all tracks -1.25 [-2.27, -0.24], leakage-free -0.08 [-0.94, +0.78].

## E. Latency, CPU 1 thread (this desktop, not a phone)

| component | ms | note |
|---|---|---|
| KLT scale / object (T3) | 1.94 (p95 3.83) | one KLT scale (gap 1), images already in memory, OpenCV 1 thread |
| ladder D0-D4 / object, batch | 0.0070 | numpy, amortised over 2000 rows |
| ladder D0-D4 / object, single pandas call | 2.014 | upper bound (pandas overhead) |
| D5 step / object | 0.0334 | HybridEKF |
| D3 VP / frame | 0.169 | line fits + intersection only; CLRNet itself already runs for the lane module |
| L2 head (int8 backbone + fp32 MLP) / crop | 0.802 | ONNX Runtime |
