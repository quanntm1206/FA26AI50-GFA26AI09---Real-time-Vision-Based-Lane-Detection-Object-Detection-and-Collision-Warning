# A0–A5 naming: keep machine definition

Source conflict dated 2026-10-17:

- `ADAS/PLAN_MULTI_MACHINE_20261017.md` Machine C proposed arms that ablate **pipeline internals** of the frozen FCW rule.
- This machine already pre-registered `ttc_proof_protocol_v1.json` arms that ablate **warning decision rules** at matched FA (ml-cpv design).

Per multi-machine plan: *"if it differs, keep theirs and note it."*

## Mapping

| ID | This machine (LOCKED) | Multi-machine doc proposal | Relation |
|---|---|---|---|
| A0 | no system | frozen E4 rule | **Different** — their A0 ≈ our A4 |
| A1 | distance threshold | raw scale-ratio TTC (no Kalman) | Different |
| A2 | time-headway | lead lane-only | Different |
| A3 | metric TTC E1/E3 | + range gate R | Different |
| A4 | scale-TTC E4 (frozen rule) | depth-based TTC | Different — their A0 ≈ our A4 |
| A5 | oracle GT-TTC=2.4 s brake | oracle lead selection | Related but not equal |

## Optional follow-on arms (NOT opened on test; design only)

If we later need the multi-machine internal ablation, register **new** IDs without renaming A0–A5:

| New ID | Meaning | Depends on |
|---|---|---|
| A6 | E4 but lead = lane-only (no corridor-strict) | runtime + corridor |
| A7 | E4 + range gate R (e.g. R=30 m as in older warn_times) | runtime |
| A8 | depth/range TTC (E1 or DA2 fused) instead of ln(h) | track_range_risk |
| A9 | E4 with oracle lead (GT in-path) | GT lead id |

Decision rule for A6–A9 remains the multi-machine wording (FA CI non-overlap AND warn-time pass-rate drop ≤ 5 pts) **only if** a separate protocol file is locked before any run.

## What stays frozen
- `ttc_proof_protocol_v1.json` decision rule for A0–A5 (matched-FA, McNemar/Holm).
- Do not retune after seeing test.
