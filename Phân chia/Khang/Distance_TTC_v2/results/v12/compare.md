# v12 ladder, KITTI -> nuScenes: comparison tables (locked run 2026-11-14T05:37:44Z)

Source: `results/v12/locked_results.json`; code commit `82ab6f4b41a70ab44cbeeaa4f2cc3aebc57e862c`, protocol commit `82ab6f4b41a70ab44cbeeaa4f2cc3aebc57e862c`. Bootstrap: cluster bootstrap, 2000 resamples, seed 17, paired; clusters = scene (nuScenes, 23), dHash cluster (KITTI Object), GT track (B1-eval). Numbers are copied from the result JSON.

nuScenes val population: 5082 objects (4345 Car/Pedestrian/Cyclist) in 23 scenes, 3377 matched by D1 boxes; KITTI Object val: 19723 objects.

## Table 1. Depth ladder, KITTI vs nuScenes (paired delta AbsRel, negative = better)

KITTI evidence = part-B selection number stored in the protocol (train OOF / DEV). nuScenes primary = D1 (YOLOv8s) boxes, GT = z_near, Car/Pedestrian/Cyclist. KITTI Object val = descriptive (D1 boxes, z_near, 6 classes); for D5 (track level) the descriptive column is the B1-eval tracks.

| comparison | KITTI evidence (part B) | KITTI Object val (desc.) | nuScenes val primary | margin | label | adopted | nuScenes GT boxes / df_exact / all classes |
|---|---|---|---|---|---|---|---|
| D1-D0 | +0.0112 [+0.0094, +0.0133] | +0.0178 [+0.0165, +0.0193] | +0.0039 [-0.0004, +0.0077] | +0.005 | no KITTI gain | False | -0.0105 (hi -0.0066) / -0.0025 (hi +0.0014) / +0.0240 (hi +0.0428) |
| D2-D1 | -0.0054 [-0.0081, -0.0019] | -0.0092 [-0.0112, -0.0068] | -0.0016 [-0.0086, +0.0042] | +0.005 | non-inferior | True | +0.0044 (hi +0.0091) / +0.0045 (hi +0.0078) / -0.0114 (hi -0.0025) |
| D3-D2 | +0.0003 [-0.0006, +0.0019] | +0.0003 [-0.0006, +0.0012] | +0.0003 [-0.0024, +0.0033] | +0.005 | no KITTI gain | False | +0.0002 (hi +0.0029) / -0.0005 (hi +0.0017) / -0.0008 (hi +0.0032) |
| D4-D2 | -0.0507 [-0.0573, -0.0445] | -0.0769 [-0.0917, -0.0659] | -0.0060 [-0.0264, +0.0049] | +0.005 | non-inferior | True | -0.0005 (hi +0.0063) / +0.0025 (hi +0.0057) / -0.0105 (hi +0.0005) |
| D5-D4 | -0.0044 [-0.0100, -0.0003] | +0.0051 [+0.0014, +0.0089] | -0.0027 [-0.0062, +0.0011] | +0.005 | non-inferior | True | n/a / n/a / -0.0047 (hi +0.0015) |
| L1-D2 | -0.0814 [-0.0894, -0.0734] | -0.0920 [-0.1144, -0.0768] | -0.0202 [-0.0366, -0.0076] | +0.005 | accuracy | True | -0.0157 (hi -0.0041) / -0.0175 (hi -0.0095) / -0.0196 (hi -0.0035) |
| L2-D4 | -0.0316 [-0.0360, -0.0271] | -0.0566 [-0.0696, -0.0473] | -0.0321 [-0.0460, -0.0174] | +0.005 | accuracy | True | +0.0027 (hi +0.0136) / -0.0102 (hi -0.0008) / -0.0403 (hi -0.0213) |
| L2-L1 | +0.0093 [+0.0072, +0.0116] | -0.0415 [-0.0474, -0.0364] | -0.0178 [-0.0328, -0.0039] | +0.005 | no KITTI gain | False | +0.0179 (hi +0.0265) / +0.0098 (hi +0.0160) / -0.0311 (hi -0.0058) |

Rung accuracy (AbsRel [CI95]):

| rung | KITTI val D1 boxes z_near | KITTI val GT boxes z_near | KITTI val D1 boxes df_exact | nuScenes D1 boxes z_near | nuScenes GT boxes z_near | nuScenes D1 boxes df_exact | nuScenes median AbsRel (D1, z_near) | nuScenes delta1 (D1, z_near) |
|---|---|---|---|---|---|---|---|---|
| D0 | 0.2213 [0.2019, 0.2480] | 0.1674 [0.1530, 0.1863] | 0.1520 [0.1437, 0.1635] | 0.1389 [0.1151, 0.1651] | 0.1377 [0.1144, 0.1624] | 0.1280 [0.1104, 0.1424] | 0.0908 | 0.838 |
| D1 | 0.2392 [0.2190, 0.2667] | 0.1753 [0.1601, 0.1949] | 0.1565 [0.1477, 0.1684] | 0.1428 [0.1198, 0.1683] | 0.1272 [0.1066, 0.1499] | 0.1254 [0.1095, 0.1392] | 0.0911 | 0.852 |
| D2 | 0.2299 [0.2091, 0.2586] | 0.1751 [0.1594, 0.1964] | 0.1536 [0.1448, 0.1661] | 0.1412 [0.1154, 0.1694] | 0.1316 [0.1101, 0.1546] | 0.1299 [0.1131, 0.1439] | 0.0965 | 0.824 |
| D3 | 0.2303 [0.2094, 0.2590] | 0.1731 [0.1574, 0.1947] | 0.1530 [0.1442, 0.1659] | 0.1415 [0.1176, 0.1690] | 0.1317 [0.1109, 0.1549] | 0.1294 [0.1134, 0.1438] | 0.0979 | 0.826 |
| D4 | 0.1530 [0.1424, 0.1675] | 0.1127 [0.1058, 0.1220] | 0.1232 [0.1189, 0.1283] | 0.1352 [0.1162, 0.1509] | 0.1310 [0.1121, 0.1521] | 0.1325 [0.1155, 0.1480] | 0.0989 | 0.813 |
| L1 | 0.1379 [0.1316, 0.1451] | 0.1090 [0.1042, 0.1145] | 0.0978 [0.0948, 0.1009] | 0.1210 [0.1036, 0.1366] | 0.1159 [0.1027, 0.1323] | 0.1124 [0.0992, 0.1248] | 0.0884 | 0.883 |
| L2 | 0.0964 [0.0938, 0.0992] | 0.0841 [0.0818, 0.0866] | 0.1154 [0.1125, 0.1187] | 0.1031 [0.0938, 0.1143] | 0.1337 [0.1191, 0.1487] | 0.1222 [0.1101, 0.1337] | 0.0719 | 0.884 |
| L2-int8 | 0.1006 [0.0979, 0.1033] | 0.0872 [0.0850, 0.0897] | 0.1175 [0.1146, 0.1208] | 0.1058 [0.0972, 0.1162] | 0.1314 [0.1177, 0.1459] | 0.1228 [0.1110, 0.1341] | 0.0769 | 0.870 |

D5 (track level) on nuScenes tracked boxes matched to GT (n=2460, 22 scenes): D4 AbsRel 0.1350, D5 AbsRel 0.1323, delta -0.0027 [-0.0062, +0.0011]. KITTI B1 tracks: D4 0.0969, D5 0.1020.

## Table 2. TTC ladder, KITTI vs nuScenes (MiD x1e4, paired delta, negative = better)

nuScenes: D1 + ByteTrack tracks, GT TTC from the 3D annotations (keyframes), cluster = scene. KITTI B1-eval: D1 + ByteTrack tracks of the pipeline, cluster = GT track. Descriptive columns are not part of the rule.

| comparison | KITTI evidence (DEV, part B / scripts/119) | KITTI B1-eval (desc.) | nuScenes primary | margin | label | adopted | label with leakage-free DEV evidence | nuScenes all classes |
|---|---|---|---|---|---|---|---|---|
| T1-T0 | -63.66 [-71.99, -55.66] | -37.33 [-47.57, -25.36] | -105.98 [-131.51, -84.86] | +5.0 | accuracy | True | accuracy | -102.63 (hi -80.38) |
| T2-T1 | -8.23 [-12.95, -3.28] | -2.89 [-6.94, +1.29] | -17.10 [-23.64, -10.60] | +5.0 | accuracy | True | accuracy | -16.01 (hi -10.48) |
| T3-T2 | -19.20 [-24.33, -14.11] | -15.09 [-19.25, -11.13] | -15.18 [-22.40, -8.44] | +5.0 | accuracy | True | accuracy | -15.86 (hi -9.47) |
| T4-T2 | -1.25 [-2.27, -0.24] | -0.29 [-1.20, +0.59] | +1.29 [-0.34, +3.01] | +5.0 | non-inferior | True | no KITTI gain | +1.07 (hi +2.55) |
| OX-M-T2 | -30.99 [-37.63, -24.46] | -1.81 [-9.24, +5.33] | +25.23 [+18.10, +33.29] | +5.0 | repetition | False | repetition | +23.59 (hi +31.35) |

Method accuracy:

| method | nuScenes MiD [CI95] (n) | nuScenes coverage | nuScenes RTE median % | nuScenes bins 0-3 / 3-6 / 6-20 | B1-eval MiD [CI95] (n) | B1-eval coverage | B1-eval false events/h | B1-eval bins 0-3 / 3-6 / 6-20 |
|---|---|---|---|---|---|---|---|---|
| T0 | 246.1 [208.3, 300.4] (1379) | 0.918 | 47.2 | 253.9 / 259.9 / 208.8 | 156.8 [140.7, 174.8] (4421) | 1.000 | 253.1 | 198.0 / 140.6 / 112.2 |
| T1 | 96.3 [85.8, 109.2] (1207) | 0.804 | 24.8 | 119.2 / 83.4 / 87.9 | 119.4 [101.0, 142.3] (4421) | 1.000 | 89.33 | 157.7 / 114.1 / 62.0 |
| T2 | 73.2 [61.2, 85.0] (1232) | 0.820 | 18.7 | 93.7 / 65.5 / 55.5 | 94.7 [83.9, 107.8] (4365) | 0.987 | 44.67 | 139.8 / 74.4 / 44.9 |
| T3 | 57.4 [50.2, 64.5] (1235) | 0.822 | 14.9 | 76.0 / 49.5 / 42.1 | 77.0 [67.6, 87.7] (4354) | 0.985 | 44.67 | 110.0 / 59.8 / 41.5 |
| T4 | 74.5 [61.2, 87.4] (1231) | 0.820 | 18.8 | 93.7 / 69.0 / 55.5 | 94.3 [83.3, 106.9] (4359) | 0.986 | 44.67 | 139.0 / 73.8 / 45.3 |
| OX-M | 96.2 [86.6, 105.2] (1200) | 0.799 | 37.7 | 145.4 / 82.8 / 52.9 | 89.6 [79.0, 101.2] (4310) | 0.975 | 104.22 | 118.8 / 69.3 / 59.1 |

nuScenes false alerts per hour: omitted: nuScenes GT is 2 Hz keyframes, no continuous GT warning events can be defined.

## Table 3. nuScenes, paper protocol (GT boxes, GT = z_center; ours = near-face estimate + 1/2 class length prior)

Paper rows are trained ON nuScenes (their val split); ours are zero-shot from KITTI on 23 val scenes of blob 01 (Car/Pedestrian/Cyclist with LiDAR points in the box), so the rows are NOT like for like.

| method | AbsRel | RMSE (m) | delta1 | training data | source |
|---|---|---|---|---|---|
| ours D0 | 0.1293 [0.1090, 0.1501] | 6.739 | 0.806 | KITTI only (zero-shot) | this run |
| ours D2 | 0.1229 [0.1036, 0.1427] | 6.457 | 0.818 | KITTI only (zero-shot) | this run |
| ours D4 | 0.1269 [0.1080, 0.1480] | 6.556 | 0.795 | KITTI only (zero-shot) | this run |
| ours L1 | 0.1079 [0.0951, 0.1239] | 5.842 | 0.871 | KITTI only (zero-shot) | this run |
| ours L2 | 0.1293 [0.1137, 0.1448] | 6.256 | 0.800 | KITTI only (zero-shot) | this run |
| SVR | 0.5765 | 19.180 | 0.3249 | nuScenes | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DisNet | 0.1847 | 8.270 | 0.7660 | nuScenes | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| Zhu & Fang | 0.1495 | 7.507 | 0.8454 | nuScenes | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DistFormer (no MoM) | 0.1116 | 6.363 | 0.9110 | nuScenes | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DistFormer (+MoM) | 0.0813 | 5.092 | 0.9533 | nuScenes | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DistFormer (+MoM), MOTSynth -> nuScenes, Pedestrian | 0.1994 | - | - | MOTSynth (zero-shot) | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |

Pedestrian only (the zero-shot paper row is Pedestrian only), GT boxes, z_center:

| method | n | AbsRel [CI95] |
|---|---|---|
| ours D0 | 1717 | 0.0662 [0.0541, 0.0801] |
| ours D2 | 1717 | 0.0799 [0.0651, 0.0953] |
| ours D4 | 1717 | 0.0856 [0.0701, 0.1023] |
| ours L1 | 1717 | 0.0965 [0.0818, 0.1160] |
| ours L2 | 1717 | 0.1040 [0.0860, 0.1216] |
| DistFormer (+MoM), MOTSynth -> nuScenes, Pedestrian | - | 0.1994 |

L_prior (KITTI train median 3D length per class, m): {"Car": 3.9, "Pedestrian": 0.84, "Cyclist": 1.73, "Truck": 8.02, "Van": 4.96, "Tram": 14.66}.

## Table 4. KITTI Object val, paper protocol (GT boxes, GT = df_exact = LiDAR p10)

Ours = near-face estimates scored against df_exact exactly as in v11; classes: all 6 prior classes ('All' row of the paper has all non-DontCare classes).

| method | AbsRel (All) | AbsRel (Car) | RMSE (Car) | delta1 (Car) | source |
|---|---|---|---|---|---|
| ours D0 | 0.1277 [0.1219, 0.1352] | 0.1328 [0.1254, 0.1428] | 3.188 | 0.878 | this run |
| ours D2 | 0.1266 [0.1202, 0.1351] | 0.1294 [0.1214, 0.1406] | 3.103 | 0.895 | this run |
| ours D4 | 0.1084 [0.1058, 0.1115] | 0.1077 [0.1048, 0.1111] | 3.123 | 0.880 | this run |
| ours L1 | 0.0816 [0.0795, 0.0837] | 0.0787 [0.0766, 0.0811] | 2.385 | 0.949 | this run |
| ours L2 | 0.1115 [0.1086, 0.1150] | 0.1108 [0.1073, 0.1152] | 2.671 | 0.870 | this run |
| SVR | 1.4720 | - | - | - | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| IPM | 0.3900 | - | - | - | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DisNet | 0.2530 | 0.2649 | 6.17 | 0.7021 | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| Zhu & Fang | 0.5410 | 0.1610 | 3.58 | 0.848 | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DepthAnythingV2-L | 0.2722 | - | - | - | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |
| DistFormer | 0.1039 | 0.0997 | 2.11 | 0.9432 | arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14 |

## Table 5. Cost, ms per object (CPU, 1 thread, this desktop; copied from part B / v11 / v10 exports)

| rung | ms / object | note |
|---|---|---|
| D0-D4 (numpy, batch amortised) | 0.0070 | single pandas row call 2.014 ms (upper bound); a phone port is plain floats |
| D3 vanishing point | 0.169 per frame | line fits only; CLRNet runs anyway for the lane module |
| D5 / T4 filter step | 0.0334 | HybridEKF step |
| L1 head (v11, int8 backbone + fp32 MLP) | 0.783 | v11 final.json |
| L2 head int8 | 0.802 | fp32 1.397 |
| T3 KLT scale cue | 1.936 | median 1.737, p95 3.829 |
| OX-M int8 (pair) | 2.630 | v10 export, median |
