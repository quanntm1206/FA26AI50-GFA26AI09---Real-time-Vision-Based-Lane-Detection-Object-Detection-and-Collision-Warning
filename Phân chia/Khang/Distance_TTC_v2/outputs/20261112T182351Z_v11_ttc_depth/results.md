# v11 step 3a: TTC from depth (FUc+R)

protocol commit 77a0d45ab0d68da1e903e6bb26bfe8610706128d

## B1-eval, yolo boxes, leakage free (hours 0.0337)

| method | MiD | MiD med | cov | n appr | paired dMiD vs EKF-h [CI95] | MiD by TTC bin | jitter | FA/h | events | warn delay s |
|---|---|---|---|---|---|---|---|---|---|---|
| EKF-h | 93.3 | 37.7 | 0.982 | 2129 | - | 0-3:130(n1034) / 3-6:76(n657) / 6-20:34(n812) | 0.051 | 29.7 | 2/2 | -0.3499999999999943 |
| DepthEKF | 123.0 | 58.9 | 0.955 | 2070 | 29.0 [17.0, 41.3] | 0-3:186(n1003) / 3-6:80(n641) / 6-20:41(n800) | 0.045 | 59.4 | 2/2 | -0.5 |
| HybridEKF | 90.0 | 34.8 | 0.981 | 2126 | -2.6 [-5.3, -0.3] | 0-3:127(n1031) / 3-6:71(n657) / 6-20:33(n812) | 0.051 | 29.7 | 2/2 | -0.3999999999999986 |

## B1-eval, yolo boxes, all frames (hours 0.0672)

| method | MiD | MiD med | cov | n appr | paired dMiD vs EKF-h [CI95] | MiD by TTC bin | jitter | FA/h | events | warn delay s |
|---|---|---|---|---|---|---|---|---|---|---|
| EKF-h | 94.7 | 45.2 | 0.987 | 4365 | - | 0-3:140(n1929) / 3-6:74(n1232) / 6-20:45(n2612) | 0.056 | 44.7 | 2/3 | -0.3499999999999943 |
| DepthEKF | 131.0 | 64.6 | 0.961 | 4248 | 39.1 [29.1, 49.7] | 0-3:219(n1859) / 3-6:73(n1204) / 6-20:52(n2579) | 0.050 | 59.6 | 3/3 | -1.0 |
| HybridEKF | 91.6 | 40.7 | 0.987 | 4363 | -3.2 [-4.9, -1.4] | 0-3:137(n1927) / 3-6:70(n1232) / 6-20:42(n2612) | 0.057 | 29.8 | 2/3 | -0.3999999999999986 |

## B1-eval, gt boxes, leakage free (hours 0.0337)

| method | MiD | MiD med | cov | n appr | paired dMiD vs EKF-h [CI95] | MiD by TTC bin | jitter | FA/h | events | warn delay s |
|---|---|---|---|---|---|---|---|---|---|---|
| EKF-h | 24.7 | 8.9 | 0.997 | 2160 | - | 0-3:40(n1045) / 3-6:12(n669) / 6-20:7(n820) | 0.040 | 0.0 | 2/2 | -0.24999999999999556 |
| DepthEKF | 94.7 | 52.2 | 0.995 | 2156 | 68.9 [56.4, 83.5] | 0-3:150(n1041) / 3-6:54(n669) / 6-20:29(n820) | 0.042 | 0.0 | 2/2 | -0.6499999999999986 |
| HybridEKF | 29.3 | 13.2 | 0.997 | 2160 | 4.6 [3.3, 6.2] | 0-3:44(n1045) / 3-6:20(n669) / 6-20:10(n820) | 0.041 | 0.0 | 2/2 | -0.44999999999999574 |

## B1-eval, gt boxes, all frames (hours 0.0672)

| method | MiD | MiD med | cov | n appr | paired dMiD vs EKF-h [CI95] | MiD by TTC bin | jitter | FA/h | events | warn delay s |
|---|---|---|---|---|---|---|---|---|---|---|
| EKF-h | 28.9 | 8.9 | 0.998 | 4411 | - | 0-3:42(n1951) / 3-6:24(n1245) / 6-20:8(n2626) | 0.052 | 0.0 | 2/3 | -0.24999999999999556 |
| DepthEKF | 108.7 | 58.1 | 0.986 | 4357 | 79.3 [67.6, 92.9] | 0-3:184(n1906) / 3-6:55(n1236) / 6-20:43(n2625) | 0.048 | 0.0 | 2/3 | -1.0 |
| HybridEKF | 32.9 | 12.9 | 0.998 | 4411 | 4.1 [3.0, 5.2] | 0-3:47(n1951) / 3-6:30(n1245) / 6-20:11(n2626) | 0.052 | 0.0 | 2/3 | -0.44999999999999574 |

## K-40 objects (clean: n = 37)

| method | MiD | median | by TTC bin |
|---|---|---|---|
| TPCV-orig-mask | 69.7 | 57.2 | 0-3:81(n13) / 3-6:104(n6) / 6-20:39(n3) |
| TPCV-orig-box | 92.2 | 60.4 | 0-3:144(n13) / 3-6:105(n6) / 6-20:41(n3) |
| FUc+R-robust | 241.3 | 170.0 | 0-3:326(n13) / 3-6:243(n6) / 6-20:270(n3) |
| FUc-robust | 117.2 | 75.2 | 0-3:161(n13) / 3-6:122(n6) / 6-20:46(n3) |
| box-ratio-robust | 73.5 | 49.0 | 0-3:80(n13) / 3-6:82(n6) / 6-20:77(n3) |
| FUc+R-tight | 225.0 | 168.5 | 0-3:253(n13) / 3-6:332(n6) / 6-20:67(n3) |
| FUc-tight | 112.2 | 64.0 | 0-3:145(n13) / 3-6:126(n6) / 6-20:37(n3) |
| box-ratio-tight | 81.7 | 63.2 | 0-3:103(n13) / 3-6:82(n6) / 6-20:62(n3) |

| paired (a - b) | dMiD [CI95] | n |
|---|---|---|
| FUc+R-robust_minus_TPCV-orig-mask | 171.6 [70.2, 296.8] | 37 |
| FUc+R-robust_minus_TPCV-orig-box | 149.1 [66.6, 235.1] | 37 |
| FUc+R-robust_minus_box-ratio-robust | 167.8 [73.1, 293.4] | 37 |
| FUc+R-robust_minus_box-ratio-tight | 159.6 [64.8, 282.9] | 37 |
| FUc+R-robust_minus_FUc-robust | 124.2 [29.9, 254.8] | 37 |
| FUc+R-robust_minus_FUc-tight | 129.1 [37.7, 248.9] | 37 |
| FUc+R-tight_minus_TPCV-orig-mask | 155.3 [96.0, 230.8] | 37 |
| FUc+R-tight_minus_TPCV-orig-box | 132.8 [86.3, 181.6] | 37 |
| FUc+R-tight_minus_box-ratio-robust | 151.5 [90.4, 231.7] | 37 |
| FUc+R-tight_minus_box-ratio-tight | 143.3 [78.7, 225.2] | 37 |
| FUc+R-tight_minus_FUc-robust | 107.9 [34.7, 203.7] | 37 |
| FUc+R-tight_minus_FUc-tight | 112.8 [44.3, 198.5] | 37 |

## K-40 objects (all: n = 86)

| method | MiD | median | by TTC bin |
|---|---|---|---|
| TPCV-orig-mask | 59.4 | 46.0 | 0-3:70(n31) / 3-6:75(n15) / 6-20:47(n6) |
| TPCV-orig-box | 71.5 | 43.6 | 0-3:104(n31) / 3-6:74(n15) / 6-20:48(n6) |
| FUc+R-robust | 205.9 | 134.8 | 0-3:286(n31) / 3-6:191(n15) / 6-20:228(n6) |
| FUc-robust | 102.5 | 71.1 | 0-3:121(n31) / 3-6:99(n15) / 6-20:76(n6) |
| box-ratio-robust | 82.8 | 60.7 | 0-3:97(n31) / 3-6:80(n15) / 6-20:70(n6) |
| FUc+R-tight | 222.3 | 161.1 | 0-3:236(n31) / 3-6:271(n15) / 6-20:122(n6) |
| FUc-tight | 97.2 | 60.2 | 0-3:103(n31) / 3-6:80(n15) / 6-20:59(n6) |
| box-ratio-tight | 80.1 | 62.7 | 0-3:97(n31) / 3-6:60(n15) / 6-20:85(n6) |

| paired (a - b) | dMiD [CI95] | n |
|---|---|---|
| FUc+R-robust_minus_TPCV-orig-mask | 146.5 [93.1, 214.0] | 86 |
| FUc+R-robust_minus_TPCV-orig-box | 134.4 [85.1, 187.6] | 86 |
| FUc+R-robust_minus_box-ratio-robust | 123.1 [76.4, 185.6] | 86 |
| FUc+R-robust_minus_box-ratio-tight | 125.8 [76.8, 190.1] | 86 |
| FUc+R-robust_minus_FUc-robust | 103.5 [59.0, 166.3] | 86 |
| FUc+R-robust_minus_FUc-tight | 108.7 [59.6, 170.1] | 86 |
| FUc+R-tight_minus_TPCV-orig-mask | 162.9 [119.2, 213.4] | 86 |
| FUc+R-tight_minus_TPCV-orig-box | 150.8 [111.8, 194.1] | 86 |
| FUc+R-tight_minus_box-ratio-robust | 139.5 [96.8, 186.4] | 86 |
| FUc+R-tight_minus_box-ratio-tight | 142.2 [96.8, 191.3] | 86 |
| FUc+R-tight_minus_FUc-robust | 119.9 [72.9, 171.1] | 86 |
| FUc+R-tight_minus_FUc-tight | 125.1 [81.0, 173.8] | 86 |

## Latency (1 CPU thread, DEV images, per detection)

| stage | mean ms | median ms | p95 ms |
|---|---|---|---|
| crop_geom_fuc | 0.294 | 0.263 | 0.408 |
| head_int8_s17 | 0.858 | 0.785 | 1.127 |
| ekf_depth | 0.013 | 0.005 | 0.036 |
| ekf_hybrid | 0.053 | 0.051 | 0.085 |
| ekf_h | 0.017 | 0.015 | 0.031 |
| total | 1.254 | 1.162 | 1.631 |

3-seed ensemble head estimate (total + 2 x head_int8_s17): 2.969 ms

## Decision flags

```
{
 "D1:yolo:leakage_free": {
  "est": 28.994015796302328,
  "ci95": [
   16.965401007058865,
   41.33035905820935
  ],
  "ci_upper_below_0": false,
  "n": 2053,
  "n_tracks": 99,
  "false_events_per_hour": 59.35696619950536,
  "ekf_h_false_events_per_hour": 29.67848309975268,
  "fa_not_worse": false
 },
 "D2:yolo:leakage_free": {
  "est": -2.582862061042443,
  "ci95": [
   -5.275102775412564,
   -0.26450228765521133
  ],
  "ci_upper_below_0": true,
  "n": 2125,
  "n_tracks": 99,
  "false_events_per_hour": 29.67848309975268,
  "ekf_h_false_events_per_hour": 29.67848309975268,
  "fa_not_worse": true
 },
 "D1:yolo:all_frames": {
  "est": 39.134305591483795,
  "ci95": [
   29.071410553059916,
   49.69950297972375
  ],
  "ci_upper_below_0": false,
  "n": 4229,
  "n_tracks": 195,
  "false_events_per_hour": 59.55334987593052,
  "ekf_h_false_events_per_hour": 44.66501240694789,
  "fa_not_worse": false
 },
 "D2:yolo:all_frames": {
  "est": -3.15789727843347,
  "ci95": [
   -4.930576984950069,
   -1.4121255973449245
  ],
  "ci_upper_below_0": true,
  "n": 4361,
  "n_tracks": 197,
  "false_events_per_hour": 29.77667493796526,
  "ekf_h_false_events_per_hour": 44.66501240694789,
  "fa_not_worse": true
 },
 "D1:gt:leakage_free": {
  "est": 68.85345200823281,
  "ci95": [
   56.43067892741963,
   83.49086396812409
  ],
  "ci_upper_below_0": false,
  "n": 2149,
  "n_tracks": 102,
  "false_events_per_hour": 0.0,
  "ekf_h_false_events_per_hour": 0.0,
  "fa_not_worse": true
 },
 "D2:gt:leakage_free": {
  "est": 4.596955554090399,
  "ci95": [
   3.2532200489858503,
   6.162015796787108
  ],
  "ci_upper_below_0": false,
  "n": 2160,
  "n_tracks": 102,
  "false_events_per_hour": 0.0,
  "ekf_h_false_events_per_hour": 0.0,
  "fa_not_worse": true
 },
 "D1:gt:all_frames": {
  "est": 79.3122707997992,
  "ci95": [
   67.60229005783334,
   92.93813961896205
  ],
  "ci_upper_below_0": false,
  "n": 4348,
  "n_tracks": 200,
  "false_events_per_hour": 0.0,
  "ekf_h_false_events_per_hour": 0.0,
  "fa_not_worse": true
 },
 "D2:gt:all_frames": {
  "est": 4.056046419714231,
  "ci95": [
   3.003678934158451,
   5.218036891415564
  ],
  "ci_upper_below_0": false,
  "n": 4411,
  "n_tracks": 202,
  "false_events_per_hour": 0.0,
  "ekf_h_false_events_per_hour": 0.0,
  "fa_not_worse": true
 },
 "K1:clean:FUc+R-robust_minus_TPCV-orig-mask": {
  "est": 171.64261252314282,
  "ci95": [
   70.20328333706159,
   296.83807047731824
  ],
  "ci_upper_below_0": false,
  "n": 37
 },
 "K1:clean:FUc+R-robust_minus_TPCV-orig-box": {
  "est": 149.09041386824637,
  "ci95": [
   66.56231053212642,
   235.0796781251152
  ],
  "ci_upper_below_0": false,
  "n": 37
 },
 "K1:clean:FUc+R-tight_minus_TPCV-orig-mask": {
  "est": 155.33402921471207,
  "ci95": [
   96.03090652618377,
   230.8265387824291
  ],
  "ci_upper_below_0": false,
  "n": 37
 },
 "K1:clean:FUc+R-tight_minus_TPCV-orig-box": {
  "est": 132.7818305598156,
  "ci95": [
   86.25260881671508,
   181.57665877925643
  ],
  "ci_upper_below_0": false,
  "n": 37
 },
 "K1:all:FUc+R-robust_minus_TPCV-orig-mask": {
  "est": 146.49202276588903,
  "ci95": [
   93.05846732017436,
   213.9664837182743
  ],
  "ci_upper_below_0": false,
  "n": 86
 },
 "K1:all:FUc+R-robust_minus_TPCV-orig-box": {
  "est": 134.44224035112006,
  "ci95": [
   85.12939599921329,
   187.6182007765413
  ],
  "ci_upper_below_0": false,
  "n": 86
 },
 "K1:all:FUc+R-tight_minus_TPCV-orig-mask": {
  "est": 162.871165582837,
  "ci95": [
   119.19735453925249,
   213.42910535059437
  ],
  "ci_upper_below_0": false,
  "n": 86
 },
 "K1:all:FUc+R-tight_minus_TPCV-orig-box": {
  "est": 150.82138316806802,
  "ci95": [
   111.80464436002431,
   194.05207899979493
  ],
  "ci_upper_below_0": false,
  "n": 86
 }
}
```
