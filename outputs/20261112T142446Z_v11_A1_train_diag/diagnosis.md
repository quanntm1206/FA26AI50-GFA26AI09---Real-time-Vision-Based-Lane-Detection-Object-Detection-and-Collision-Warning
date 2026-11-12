# A1 train-only diagnosis (df_exact GT, GT boxes, train-fitted methods: IN-SAMPLE)

n objects = 18991 (train, df_exact>0, 6 prior classes)

## B1: AbsRel 0.1317, median 0.0729, without top 1% errors 0.1051

share of total error from the worst k% objects: top0.5% 0.146, top1% 0.209, top5% 0.376, top10% 0.477

class:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| Car | 14100 | 0.742 | 0.1298 | 0.732 |
| Cyclist | 725 | 0.038 | 0.0782 | 0.023 |
| Pedestrian | 2192 | 0.115 | 0.0817 | 0.072 |
| Tram | 200 | 0.011 | 0.3054 | 0.024 |
| Truck | 481 | 0.025 | 0.2528 | 0.049 |
| Van | 1293 | 0.068 | 0.1953 | 0.101 |

truncated(label):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| (0,0.3] | 685 | 0.036 | 0.1275 | 0.035 |
| (0.3,0.6] | 546 | 0.029 | 0.1615 | 0.035 |
| (0.6,1] | 1140 | 0.060 | 0.7541 | 0.344 |
| 0 | 16620 | 0.875 | 0.0882 | 0.586 |

touches_border(box):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| no | 16609 | 0.875 | 0.0882 | 0.586 |
| yes | 2382 | 0.125 | 0.4350 | 0.414 |

distance_bin:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 0-10 | 2763 | 0.145 | 0.3772 | 0.417 |
| 10-20 | 4438 | 0.234 | 0.1006 | 0.178 |
| 20-40 | 7707 | 0.406 | 0.0871 | 0.269 |
| 40+ | 4083 | 0.215 | 0.0834 | 0.136 |

n_points:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 20-99 | 6332 | 0.333 | 0.0809 | 0.205 |
| 5-19 | 2568 | 0.135 | 0.0680 | 0.070 |
| <5 | 668 | 0.035 | 0.0603 | 0.016 |
| >=100 | 9423 | 0.496 | 0.1882 | 0.709 |

worst 1% profile: {"n": 189, "median_df_exact": 2.0431471425784378, "median_z_near": 0.9132029350107138, "median_truncated": 0.99, "share_truncated_gt0": 1.0, "share_touch_border": 1.0, "share_df_below_5m": 1.0, "median_pred_over_gt": 3.06816240823653, "class_counts": {"Car": 161, "Van": 13, "Truck": 9, "Tram": 4, "Pedestrian": 2}, "median_n_points": 4796.0, "median_df_over_zcenter": 0.7057050617371522}

## V2-M: AbsRel 0.1239, median 0.0636, without top 1% errors 0.0958

share of total error from the worst k% objects: top0.5% 0.163, top1% 0.235, top5% 0.421, top10% 0.521

class:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| Car | 14100 | 0.742 | 0.1225 | 0.734 |
| Cyclist | 725 | 0.038 | 0.0788 | 0.024 |
| Pedestrian | 2192 | 0.115 | 0.0761 | 0.071 |
| Tram | 200 | 0.011 | 0.3135 | 0.027 |
| Truck | 481 | 0.025 | 0.1980 | 0.040 |
| Van | 1293 | 0.068 | 0.1891 | 0.104 |

truncated(label):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| (0,0.3] | 685 | 0.036 | 0.1189 | 0.035 |
| (0.3,0.6] | 546 | 0.029 | 0.1595 | 0.037 |
| (0.6,1] | 1140 | 0.060 | 0.8008 | 0.388 |
| 0 | 16620 | 0.875 | 0.0765 | 0.540 |

touches_border(box):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| no | 16609 | 0.875 | 0.0765 | 0.540 |
| yes | 2382 | 0.125 | 0.4542 | 0.460 |

distance_bin:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 0-10 | 2763 | 0.145 | 0.3907 | 0.459 |
| 10-20 | 4438 | 0.234 | 0.0899 | 0.169 |
| 20-40 | 7707 | 0.406 | 0.0746 | 0.244 |
| 40+ | 4083 | 0.215 | 0.0734 | 0.127 |

n_points:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 20-99 | 6332 | 0.333 | 0.0709 | 0.191 |
| 5-19 | 2568 | 0.135 | 0.0626 | 0.068 |
| <5 | 668 | 0.035 | 0.0598 | 0.017 |
| >=100 | 9423 | 0.496 | 0.1808 | 0.724 |

worst 1% profile: {"n": 189, "median_df_exact": 2.0431471425784378, "median_z_near": 0.9132029350107138, "median_truncated": 0.99, "share_truncated_gt0": 1.0, "share_touch_border": 1.0, "share_df_below_5m": 1.0, "median_pred_over_gt": 3.172377657643143, "class_counts": {"Car": 160, "Van": 13, "Truck": 10, "Tram": 4, "Pedestrian": 2}, "median_n_points": 4796.0, "median_df_over_zcenter": 0.7005461534760467}

## FUc: AbsRel 0.1279, median 0.0686, without top 1% errors 0.0999

share of total error from the worst k% objects: top0.5% 0.158, top1% 0.227, top5% 0.405, top10% 0.501

class:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| Car | 14100 | 0.742 | 0.1300 | 0.755 |
| Cyclist | 725 | 0.038 | 0.0798 | 0.024 |
| Pedestrian | 2192 | 0.115 | 0.0650 | 0.059 |
| Tram | 200 | 0.011 | 0.3091 | 0.025 |
| Truck | 481 | 0.025 | 0.1935 | 0.038 |
| Van | 1293 | 0.068 | 0.1855 | 0.099 |

truncated(label):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| (0,0.3] | 685 | 0.036 | 0.1271 | 0.036 |
| (0.3,0.6] | 546 | 0.029 | 0.1665 | 0.037 |
| (0.6,1] | 1140 | 0.060 | 0.7998 | 0.376 |
| 0 | 16620 | 0.875 | 0.0805 | 0.551 |

touches_border(box):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| no | 16609 | 0.875 | 0.0805 | 0.551 |
| yes | 2382 | 0.125 | 0.4577 | 0.449 |

distance_bin:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 0-10 | 2763 | 0.145 | 0.3877 | 0.441 |
| 10-20 | 4438 | 0.234 | 0.0897 | 0.164 |
| 20-40 | 7707 | 0.406 | 0.0802 | 0.255 |
| 40+ | 4083 | 0.215 | 0.0834 | 0.140 |

n_points:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 20-99 | 6332 | 0.333 | 0.0778 | 0.203 |
| 5-19 | 2568 | 0.135 | 0.0734 | 0.078 |
| <5 | 668 | 0.035 | 0.0665 | 0.018 |
| >=100 | 9423 | 0.496 | 0.1807 | 0.701 |

worst 1% profile: {"n": 189, "median_df_exact": 2.0431471425784378, "median_z_near": 0.9132224481758344, "median_truncated": 0.99, "share_truncated_gt0": 1.0, "share_touch_border": 1.0, "share_df_below_5m": 1.0, "median_pred_over_gt": 3.1723776576431435, "class_counts": {"Car": 160, "Van": 13, "Truck": 10, "Tram": 4, "Pedestrian": 2}, "median_n_points": 4752.0, "median_df_over_zcenter": 0.7005461534760467}

## B2e: AbsRel 0.1290, median 0.0682, without top 1% errors 0.0987

share of total error from the worst k% objects: top0.5% 0.179, top1% 0.243, top5% 0.416, top10% 0.513

class:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| Car | 14100 | 0.742 | 0.1221 | 0.703 |
| Cyclist | 725 | 0.038 | 0.0808 | 0.024 |
| Pedestrian | 2192 | 0.115 | 0.0761 | 0.068 |
| Tram | 200 | 0.011 | 0.4082 | 0.033 |
| Truck | 481 | 0.025 | 0.2921 | 0.057 |
| Van | 1293 | 0.068 | 0.2161 | 0.114 |

truncated(label):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| (0,0.3] | 685 | 0.036 | 0.1279 | 0.036 |
| (0.3,0.6] | 546 | 0.029 | 0.1727 | 0.038 |
| (0.6,1] | 1140 | 0.060 | 0.8287 | 0.386 |
| 0 | 16620 | 0.875 | 0.0796 | 0.540 |

touches_border(box):

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| no | 16609 | 0.875 | 0.0796 | 0.540 |
| yes | 2382 | 0.125 | 0.4734 | 0.460 |

distance_bin:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 0-10 | 2763 | 0.145 | 0.4045 | 0.456 |
| 10-20 | 4438 | 0.234 | 0.0929 | 0.168 |
| 20-40 | 7707 | 0.406 | 0.0817 | 0.257 |
| 40+ | 4083 | 0.215 | 0.0710 | 0.118 |

n_points:

| group | n | n share | mean AbsRel | share of total error |
|---|---|---|---|---|
| 20-99 | 6332 | 0.333 | 0.0729 | 0.188 |
| 5-19 | 2568 | 0.135 | 0.0701 | 0.074 |
| <5 | 668 | 0.035 | 0.0632 | 0.017 |
| >=100 | 9423 | 0.496 | 0.1874 | 0.721 |

worst 1% profile: {"n": 189, "median_df_exact": 2.095861958037512, "median_z_near": 1.0575844545409598, "median_truncated": 0.99, "share_truncated_gt0": 1.0, "share_touch_border": 1.0, "share_df_below_5m": 0.9947089947089947, "median_pred_over_gt": 3.064983187899784, "class_counts": {"Car": 150, "Van": 16, "Truck": 13, "Tram": 7, "Pedestrian": 3}, "median_n_points": 4936.0, "median_df_over_zcenter": 0.6716402537995289}
