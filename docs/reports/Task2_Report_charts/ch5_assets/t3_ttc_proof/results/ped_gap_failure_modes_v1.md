# Ped gap failure modes (Day1)

UTC: 2026-10-18T10:31:29.234860+00:00

## Summary
- Ped test n=16, runtime mapped=16
- Avoid: A0=0.625, A4=0.625, A5=1.000
- Paired: both_avoid=10, a4_only=0, a0_only=0, both_hit=6
- Mode counts: {'ok_both': 10, 'both_hit_a4_silent': 6}
- **Top mode:** `ok_both`

## A6 recommendation
- **A6:** E4 scale-TTC (thr=3.5) but emit warning only when GT phase==cross (ped phase gate)
- Rationale: pre_cross_warns=0, a4_silent=16, cross_but_silent=16, a4_only=0, a0_only=0; phase gate targets premature/irrelevant warns off-cross and focuses on crossing window.
- Optional A7: E4 with debounce=3 on ped only (explore on ped_dev if A6 insufficient)

## Episode table
| episode | weather | A0 | A4 | A5 | A4_t_warn | warn_phase | mode |
|---|---|:-:|:-:|:-:|---:|---|---|
| `ep000_PED_ClearNoon_20kmh_0010` | ClearNoon | 1 | 1 | 1 | None | None | ok_both |
| `ep001_PED_ClearNight_20kmh_0010` | ClearNight | 1 | 1 | 1 | None | None | ok_both |
| `ep002_PED_ClearNoon_20kmh_0011` | ClearNoon | 1 | 1 | 1 | None | None | ok_both |
| `ep003_PED_ClearNight_20kmh_0011` | ClearNight | 1 | 1 | 1 | None | None | ok_both |
| `ep004_PED_ClearNoon_30kmh_0010` | ClearNoon | 0 | 0 | 1 | None | None | both_hit_a4_silent |
| `ep005_PED_ClearNight_30kmh_0010` | ClearNight | 0 | 0 | 1 | None | None | both_hit_a4_silent |
| `ep006_PED_ClearNoon_30kmh_0011` | ClearNoon | 0 | 0 | 1 | None | None | both_hit_a4_silent |
| `ep007_PED_ClearNight_30kmh_0011` | ClearNight | 0 | 0 | 1 | None | None | both_hit_a4_silent |
| `ep008_PED_ClearNoon_40kmh_0010` | ClearNoon | 1 | 1 | 1 | None | None | ok_both |
| `ep009_PED_ClearNight_40kmh_0010` | ClearNight | 1 | 1 | 1 | None | None | ok_both |
| `ep010_PED_ClearNoon_40kmh_0011` | ClearNoon | 1 | 1 | 1 | None | None | ok_both |
| `ep011_PED_ClearNight_40kmh_0011` | ClearNight | 1 | 1 | 1 | None | None | ok_both |
| `ep012_PED_ClearNoon_50kmh_0010` | ClearNoon | 1 | 1 | 1 | None | None | ok_both |
| `ep013_PED_ClearNight_50kmh_0010` | ClearNight | 1 | 1 | 1 | None | None | ok_both |
| `ep014_PED_ClearNoon_50kmh_0011` | ClearNoon | 0 | 0 | 1 | None | None | both_hit_a4_silent |
| `ep015_PED_ClearNight_50kmh_0011` | ClearNight | 0 | 0 | 1 | None | None | both_hit_a4_silent |
