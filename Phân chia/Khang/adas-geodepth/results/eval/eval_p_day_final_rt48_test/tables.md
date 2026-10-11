Common set n = 2776 (of 2776 eval rows); primary = abs_rel
| method | n | abs_rel | mae | rmse | delta1 | p90_abs_err | own_coverage |
|---|---|---|---|---|---|---|---|
| b_shape_ens_48 | 2776 | 0.0709 | 2.092 | 3.324 | 0.9373 | 5.098 | 1.000 |
| disnet_ens | 2776 | 0.0920 | 2.564 | 3.642 | 0.9179 | 5.467 | 1.000 |
| a_type_prior_48 | 2776 | 0.0939 | 2.975 | 5.073 | 0.8973 | 6.545 | 1.000 |
| g1_class_prior | 2776 | 0.1017 | 3.110 | 5.244 | 0.8764 | 7.042 | 1.000 |

AbsRel by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.1115 | 0.0934 | 0.0915 | 0.0983 | 0.1616 |
| a_type_prior_48 | 0.0806 | 0.0820 | 0.0853 | 0.0951 | 0.1614 |
| disnet_ens | 0.0925 | 0.0982 | 0.0955 | 0.0843 | 0.0889 |
| b_shape_ens_48 | 0.0578 | 0.0680 | 0.0700 | 0.0738 | 0.0814 |

MAE (m) by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.8188 | 1.433 | 2.274 | 3.775 | 9.977 |
| a_type_prior_48 | 0.5875 | 1.278 | 2.112 | 3.669 | 9.961 |
| disnet_ens | 0.7048 | 1.510 | 2.374 | 3.195 | 5.396 |
| b_shape_ens_48 | 0.4340 | 1.060 | 1.734 | 2.813 | 4.934 |

AbsRel by class
| method | Car | Truck | Van |
|---|---|---|---|
| g1_class_prior | 0.0710 | 0.2053 | 0.2905 |
| a_type_prior_48 | 0.0705 | 0.1941 | 0.2354 |
| disnet_ens | 0.0723 | 0.1707 | 0.2111 |
| b_shape_ens_48 | 0.0542 | 0.1293 | 0.1729 |

Paired bootstrap vs disnet_ens (delta of per-object abs_rel error; better = CI95 high < 0)
| method | delta | ci_low | ci_high | better | n |
|---|---|---|---|---|---|
| g1_class_prior | 0.0097 | 0.0077 | 0.0117 | False | 2776 |
| a_type_prior_48 | 0.0020 | -0.0002 | 0.0041 | False | 2776 |
| b_shape_ens_48 | -0.0211 | -0.0230 | -0.0192 | True | 2776 |
