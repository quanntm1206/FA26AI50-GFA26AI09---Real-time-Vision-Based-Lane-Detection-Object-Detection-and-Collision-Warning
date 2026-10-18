# A22 Decision Pack (v1)

Updated: 2026-10-18T13:58:55.581004+00:00

## Question
Is **A22** the deployable ped FCW stack under locked reaction_s=1.2 / brake=1.0?

## Verdict
| Item | Status | Strength |
|---|---|---|
| Deploy A22 (ped superior directional + hwy/FA identity) | **Yes** | **Moderate** |
| SoftRain/Fog FCW | Deferred out of corpus | — |
| Save ep006/014/015 offline | **No** | **Strong negative** |
| Latency FINAL | Closed (p50=10.93 ms) | Established |
| `remaining_hard_blocks` | `[]` | — |

## Ped14 rates (holdout)
| Arm | Avoided | Rate | 95% CI |
|---|---|---|---|
| A4 | 8/14 | 0.571 | [0.28860940003830743, 0.8233889100178821] |
| A21 | 10/14 | 0.714 | [0.41896474281633905, 0.9161106816928725] |
| A22 | 11/14 | 0.786 | [0.4920243229515281, 0.9534207121101327] |

Paired vs A4: help=3 hurt=0; McNemar n01=3 n10=0 **p=0.25** — **not Strong**.

## Sandwich gates
```json
{
  "ped_no_hurt_A21": true,
  "ped_help_vs_A21": 1,
  "ped_help_vs_A4": 3,
  "ped_hurt_A4": 0,
  "dev_no_hurt_A21": true,
  "hwy_eq_A4": true,
  "fa_eq_A4": true
}
```

## Fail ceiling (ep006/014/015)
Offline FCW cannot open under lock (`n_open_under_lock=0`). See `ped_cf_fail_hardblock_proof.json`.

## Reproduce
Inputs: `a22_holdout_sandwich.json`, `a22_holdout_ped14.json`, `ped_cf_fail_hardblock_proof.json`, `gap_register_closure.json`, `latency_status_FINAL_v1.json`  
Builder: `scripts/build_a22_decision_pack.py`

## Stats harden (disclosure)
- Diff A22-A4 rate: 0.2143
- Bootstrap 95% CI (5000, seed 17): [0.0, 0.4286]
- LOO: see `results/rie_v2/a22_stats_harden_v1.json`
- Strength remains **Moderate** (do not upgrade to Strong).
