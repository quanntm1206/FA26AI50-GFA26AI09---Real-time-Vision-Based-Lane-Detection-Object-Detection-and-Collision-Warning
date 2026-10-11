Common set n = 692 (of 692 eval rows); primary = abs_rel
| method | n | abs_rel | mae | rmse | delta1 | p90_abs_err | own_coverage |
|---|---|---|---|---|---|---|---|
| abl_type_anchor_no_type_feat | 692 | 0.0484 | 1.469 | 2.208 | 0.9928 | 3.132 | 1.000 |
| abl_full | 692 | 0.0488 | 1.430 | 2.073 | 0.9928 | 3.198 | 1.000 |
| abl_g1_anchor_type_feat | 692 | 0.0493 | 1.436 | 2.104 | 0.9870 | 3.339 | 1.000 |
| abl_g1_anchor_no_types | 692 | 0.0498 | 1.517 | 2.350 | 1.000 | 3.327 | 1.000 |

AbsRel by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| abl_full | 0.0445 | 0.0593 | 0.0514 | 0.0471 | 0.0323 |
| abl_type_anchor_no_type_feat | 0.0417 | 0.0558 | 0.0471 | 0.0514 | 0.0355 |
| abl_g1_anchor_type_feat | 0.0426 | 0.0608 | 0.0509 | 0.0495 | 0.0295 |
| abl_g1_anchor_no_types | 0.0473 | 0.0649 | 0.0439 | 0.0517 | 0.0415 |

MAE (m) by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| abl_full | 0.3401 | 0.9429 | 1.244 | 1.870 | 2.020 |
| abl_type_anchor_no_type_feat | 0.3195 | 0.8928 | 1.145 | 2.055 | 2.249 |
| abl_g1_anchor_type_feat | 0.3303 | 0.9688 | 1.234 | 1.963 | 1.811 |
| abl_g1_anchor_no_types | 0.3660 | 1.037 | 1.060 | 2.060 | 2.693 |

AbsRel by class
| method | Car | Van |
|---|---|---|
| abl_full | 0.0447 | 0.1206 |
| abl_type_anchor_no_type_feat | 0.0443 | 0.1175 |
| abl_g1_anchor_type_feat | 0.0450 | 0.1229 |
| abl_g1_anchor_no_types | 0.0443 | 0.1456 |

Paired bootstrap vs abl_g1_anchor_no_types (delta of per-object abs_rel error; better = CI95 high < 0)
| method | delta | ci_low | ci_high | better | n |
|---|---|---|---|---|---|
| abl_full | -0.0010 | -0.0037 | 0.0019 | False | 692 |
| abl_type_anchor_no_type_feat | -0.0015 | -0.0037 | 0.0009 | False | 692 |
| abl_g1_anchor_type_feat | -0.0005 | -0.0034 | 0.0024 | False | 692 |
