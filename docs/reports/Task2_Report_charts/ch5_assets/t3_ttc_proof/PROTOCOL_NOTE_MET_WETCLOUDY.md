# PROTOCOL_NOTE — met-weather WetCloudyNoon sensitivity (optional pack)

Updated: 2026-10-18T12:30:09.606330+00:00

## Question
Does A4 >= A1/A2 sign hold under meteorological WetCloudyNoon (weather_adverse=True) vs ClearNoon?

## Pool (disclose)
`optional/capture_fcw_v2` + `optional/runtime_fcw_v2_51` (n=51: ClearNoon=33, WetCloudyNoon=18).
**Not** the sealed matched-FA pass1 highway/ped test-once set.

## Decision rule
Locked cell reaction_s=1.2, brake=1.0: A4 rate >= A1 and >= A2 within each weather cell.
Also check 3x2 tau x brake grid sign-hold within each weather.

## Result
- ClearNoon: A4=0.545, A1=0.152, A2=0.091 — holds
- WetCloudyNoon: A4=0.722, A1=0.222, A2=0.111 — holds
- grid_sign_holds_all_cells=True

## Strength
**Moderate** — real CF avoid on wet/cloud CARLA GT+runtime, but optional pack (selection not matched-FA locked) and WetCloudy != SoftRain/Fog.

## Still blocked
SoftRain local mirrors are capture_report-only (frames missing). Fog/HardRain absent.
