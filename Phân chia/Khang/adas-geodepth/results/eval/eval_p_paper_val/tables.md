Common set n = 12545 (of 12545 eval rows); primary = abs_rel
| method | n | abs_rel | mae | rmse | delta1 | p90_abs_err | own_coverage |
|---|---|---|---|---|---|---|---|
| b_shape_ens_24 | 12545 | 0.0585 | 1.660 | 2.508 | 0.9781 | 3.912 | 1.000 |
| disnet_ens | 12545 | 0.0627 | 1.701 | 2.436 | 0.9835 | 3.793 | 1.000 |
| g1_class_prior | 12545 | 0.0710 | 2.027 | 3.045 | 0.9825 | 4.518 | 1.000 |
| a_type_prior_24 | 12545 | 0.0721 | 2.086 | 3.154 | 0.9758 | 4.881 | 1.000 |

AbsRel by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.0821 | 0.0614 | 0.0702 | 0.0721 | 0.0865 |
| a_type_prior_24 | 0.0729 | 0.0602 | 0.0747 | 0.0764 | 0.0860 |
| disnet_ens | 0.0699 | 0.0612 | 0.0646 | 0.0620 | 0.0565 |
| b_shape_ens_24 | 0.0510 | 0.0528 | 0.0632 | 0.0625 | 0.0576 |

MAE (m) by GT range bin
| method | 0-10 | 10-20 | 20-30 | 30-50 | >50 |
|---|---|---|---|---|---|
| g1_class_prior | 0.5432 | 0.9298 | 1.738 | 2.776 | 5.232 |
| a_type_prior_24 | 0.4741 | 0.9198 | 1.853 | 2.919 | 5.206 |
| disnet_ens | 0.4793 | 0.9212 | 1.605 | 2.373 | 3.392 |
| b_shape_ens_24 | 0.3649 | 0.8044 | 1.567 | 2.392 | 3.458 |

AbsRel by class
| method | Car |
|---|---|
| g1_class_prior | 0.0710 |
| a_type_prior_24 | 0.0721 |
| disnet_ens | 0.0627 |
| b_shape_ens_24 | 0.0585 |

Paired bootstrap vs disnet_ens (delta of per-object abs_rel error; better = CI95 high < 0)
| method | delta | ci_low | ci_high | better | n |
|---|---|---|---|---|---|
| g1_class_prior | 0.0083 | 0.0078 | 0.0088 | False | 12545 |
| a_type_prior_24 | 0.0094 | 0.0087 | 0.0101 | False | 12545 |
| b_shape_ens_24 | -0.0042 | -0.0050 | -0.0034 | True | 12545 |
