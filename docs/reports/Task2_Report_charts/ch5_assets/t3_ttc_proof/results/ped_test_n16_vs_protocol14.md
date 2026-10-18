# Ped test n=16 vs protocol ped_test_n=14

Generated: 2026-10-18T08:00:51.865347+00:00

## Verdict

- Local crash_v2 `pass1_ped_test/frames.jsonl` has **16** distinct episodes.
- Locked score2 asset `analysis/score2_test_ped_b1.0.json` scores **14** episodes.
- Protocol [`ttc_proof_protocol_v1.json`](../ttc_proof_protocol_v1.json) `splits.test_once.ped_test_n` = **14** (matches score2, not the full pack).
- **Do not edit locked protocol.** Disclose that matched-FA test-once on this machine used the full pack (16 ped + 34 highway = 50).

## Two episodes in pack but absent from score2 ped list

| Episode | Note |
|---|---|
| `ep012_PED_ClearNoon_50kmh_0010` | Present in frames.jsonl; not in score2_test_ped_b1.0 |
| `ep013_PED_ClearNight_50kmh_0010` | Present in frames.jsonl; not in score2_test_ped_b1.0 |

Missing from pack vs score2: (none)

## Full pack list (n=16)

- `ep000_PED_ClearNoon_20kmh_0010`
- `ep001_PED_ClearNight_20kmh_0010`
- `ep002_PED_ClearNoon_20kmh_0011`
- `ep003_PED_ClearNight_20kmh_0011`
- `ep004_PED_ClearNoon_30kmh_0010`
- `ep005_PED_ClearNight_30kmh_0010`
- `ep006_PED_ClearNoon_30kmh_0011`
- `ep007_PED_ClearNight_30kmh_0011`
- `ep008_PED_ClearNoon_40kmh_0010`
- `ep009_PED_ClearNight_40kmh_0010`
- `ep010_PED_ClearNoon_40kmh_0011`
- `ep011_PED_ClearNight_40kmh_0011`
- `ep012_PED_ClearNoon_50kmh_0010`
- `ep013_PED_ClearNight_50kmh_0010`
- `ep014_PED_ClearNoon_50kmh_0011`
- `ep015_PED_ClearNight_50kmh_0011`

## Score2 list (n=14)

- `ep000_PED_ClearNoon_20kmh_0010`
- `ep001_PED_ClearNight_20kmh_0010`
- `ep002_PED_ClearNoon_20kmh_0011`
- `ep003_PED_ClearNight_20kmh_0011`
- `ep004_PED_ClearNoon_30kmh_0010`
- `ep005_PED_ClearNight_30kmh_0010`
- `ep006_PED_ClearNoon_30kmh_0011`
- `ep007_PED_ClearNight_30kmh_0011`
- `ep008_PED_ClearNoon_40kmh_0010`
- `ep009_PED_ClearNight_40kmh_0010`
- `ep010_PED_ClearNoon_40kmh_0011`
- `ep011_PED_ClearNight_40kmh_0011`
- `ep014_PED_ClearNoon_50kmh_0011`
- `ep015_PED_ClearNight_50kmh_0011`

## Reporting guidance for §4.11

- Cite overall n=50 with per-split table (highway 34 / ped 16).
- When comparing to locked score2 ped rates, either drop the two extra eps or footnote that score2 used 14.
- A4=A0 on ped (0.625); A4 gains are highway-only in this pack.
