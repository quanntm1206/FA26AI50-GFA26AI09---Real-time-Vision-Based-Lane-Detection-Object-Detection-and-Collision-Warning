# Section 4.11 draft — Matched-FA TTC proof (A0–A5)

Draft locked from real crash_v2 results on RTX 4060.  
Source pack: `decision_pack_v1.json` / AFK6 artifacts.  
Updated: 2026-10-18T10:30:28.484161+00:00

## Question
Does scale-TTC (E4 / arm A4) improve crash avoidance vs no-system (A0) and simple baselines (A1 distance, A2 headway) at matched false-alarm operating point?

## Established results
- Test-once n=50 (highway 34 + ped pack 16); protocol lists ped_test_n=14 (disclose; see ped_test_n16_vs_protocol14).
- Avoid rates (Clopper in decision pack): A0=0.48, A1=0.28, A2=0.28, A3_E1=0.24, A3_E3=0.34, **A4=0.70**, A5=0.86.
- **C3** A4>A0: True (McNemar).
- **C4** A4≥A1,A2 Holm: True (adj p≈3.89e-05).
- Sensitivity τ×brake grid: A4 advantage sign holds (`sensitivity_real_v1.json`).
- FA A4: 2.05/10min (Poisson CI95 0.75–4.45).

## Per-split (critical disclose)
| Arm | Highway n=34 | Ped n=16 |
|---|---:|---:|
| A0 | 0.412 | 0.625 |
| A4 | **0.735** | 0.625 |
| A5 | 0.794 | 1.000 |

A4 gains are **highway-only** in this pack; on ped, A4=A0.

## Semantics
- **A0 “avoided”** = analytic `predict_outcome(t_warn=None)` using pass-1 gap≤0.5 m kinematics — not a braking oracle.
- A4 = frozen E4 scale-TTC rule (threshold 3.5 s, lane+corridor-strict).
- E3 AbsRel ~3.1 on capture_fcw_v2 is **not reportable** as accuracy (`c1_e3_audit_v1`); cite E4 AbsRel~0.62 / F1@3.5s instead.

## Caveats
- Ped pack n=16 vs locked score2 ped n=14 (ep012/ep013 50kmh_0010 absent from score2).
- Do not retune thresholds after seeing test-once.
- Latency detector stamp remains separate (NOT_FINAL until clocks locked).

## Pointers
- `results/decision_pack_v1.json`, `CLAIMS_MAP.md`, `BRANCH_README.md`
