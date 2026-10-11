Common set n = 692 (of 692 eval rows); primary = abs_rel
| method | n | abs_rel | mae | rmse | delta1 | p90_abs_err | own_coverage |
|---|---|---|---|---|---|---|---|
| g1_class_prior | 692 | 0.0722 | 2.336 | 3.682 | 0.9754 | 4.625 | 1.000 |
| metric3d_box_core | 692 | 0.1447 | 4.659 | 8.397 | 0.8049 | 9.858 | 1.000 |
| dav2_box_core | 692 | 0.2521 | 7.344 | 9.975 | 0.5014 | 14.629 | 1.000 |

AbsRel by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.0841 | 0.0707 | 0.0624 | 0.0763 | 0.0876 |
| dav2_box_core | 0.2580 | 0.2666 | 0.2650 | 0.2474 | 0.2000 |
| metric3d_box_core | 0.0298 | 0.1006 | 0.1699 | 0.1618 | 0.1383 |

MAE (m) by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.5852 | 1.121 | 1.517 | 2.954 | 5.835 |
| dav2_box_core | 1.952 | 4.092 | 6.314 | 9.490 | 11.982 |
| metric3d_box_core | 0.2401 | 1.602 | 4.018 | 6.318 | 8.689 |

AbsRel by class
| method | Car | Van |
|---|---|---|
| g1_class_prior | 0.0652 | 0.1929 |
| dav2_box_core | 0.2513 | 0.2654 |
| metric3d_box_core | 0.1467 | 0.1114 |

Paired bootstrap vs g1_class_prior (delta of per-object abs_rel error; better = CI95 high < 0)
| method | delta | ci_low | ci_high | better | n |
|---|---|---|---|---|---|
| dav2_box_core | 0.1799 | 0.1667 | 0.1937 | False | 692 |
| metric3d_box_core | 0.0726 | 0.0588 | 0.0867 | False | 692 |
