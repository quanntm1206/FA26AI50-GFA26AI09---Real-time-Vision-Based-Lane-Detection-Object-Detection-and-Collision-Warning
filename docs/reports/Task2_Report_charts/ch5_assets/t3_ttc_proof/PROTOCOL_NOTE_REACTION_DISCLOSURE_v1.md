# PROTOCOL_NOTE — reaction sensitivity disclosure v1

Updated: 2026-10-18

## Question
Under warn-at-first-person-det, which reaction budgets CF-open ep006/014/015?

## Locked
- Deploy remains `reaction_s=1.2`, `brake=1.0`
- No A4 threshold retune
- Disclosure only (not a deploy change)

## Evidence
`results/rie_v2/reaction_sensitivity_disclosure_v1.json` (from `ped_cf_fail_hardblock_proof.json`)

## Observed
- ep006: opens at reaction <= 1.0; **fails at 1.2**
- ep014 / ep015: do not open at reaction in {0.5..1.2} at first det — need earlier detection

## Established
- **Strong (disclosure):** lowering deploy reaction would be a protocol change; it is not applied.
- Deploy stack remains **A22** @ 1.2

## Do not claim
- That reaction retune is accepted for production deploy
