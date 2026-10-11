Common set n = 2776 (of 2776 eval rows); primary = abs_rel
| method | n | abs_rel | mae | rmse | delta1 | p90_abs_err | own_coverage |
|---|---|---|---|---|---|---|---|
| g1_class_prior | 2776 | 0.1017 | 3.110 | 5.244 | 0.8764 | 7.042 | 1.000 |
| metric3d_box_core | 2776 | 0.1277 | 3.942 | 7.310 | 0.7853 | 11.213 | 1.000 |
| dav2_box_core | 2776 | 0.2941 | 7.919 | 9.758 | 0.3422 | 15.660 | 1.000 |

AbsRel by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.1115 | 0.0934 | 0.0915 | 0.0983 | 0.1616 |
| dav2_box_core | 0.2700 | 0.3139 | 0.3271 | 0.2847 | 0.1842 |
| metric3d_box_core | 0.0439 | 0.1277 | 0.1383 | 0.1214 | 0.1790 |

MAE (m) by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.8188 | 1.433 | 2.274 | 3.775 | 9.977 |
| dav2_box_core | 2.034 | 4.870 | 8.121 | 10.560 | 11.312 |
| metric3d_box_core | 0.3470 | 2.076 | 3.417 | 4.602 | 11.368 |

AbsRel by class
| method | Car | Truck | Van |
|---|---|---|---|
| g1_class_prior | 0.0710 | 0.2053 | 0.2905 |
| dav2_box_core | 0.2935 | 0.1964 | 0.3117 |
| metric3d_box_core | 0.1225 | 0.1355 | 0.1614 |

Paired bootstrap vs g1_class_prior (delta of per-object abs_rel error; better = CI95 high < 0)
| method | delta | ci_low | ci_high | better | n |
|---|---|---|---|---|---|
| dav2_box_core | 0.1925 | 0.1855 | 0.1993 | False | 2776 |
| metric3d_box_core | 0.0261 | 0.0189 | 0.0334 | False | 2776 |
