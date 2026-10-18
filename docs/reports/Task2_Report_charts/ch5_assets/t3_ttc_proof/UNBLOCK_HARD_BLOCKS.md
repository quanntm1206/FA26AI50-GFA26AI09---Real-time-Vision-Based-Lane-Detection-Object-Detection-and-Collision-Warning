# Unblock hard blocks

## CURRENT v10 (2026-10-18T13:39:09.8129632Z)
All report-blocking hard blocks resolved or reclassified:
- LAT → FINAL closed
- SoftRain/Fog → Deferred stretch (`DATA_REQUEST_SOFTAIN_FCW.md`)
- Ped 3eps → Established negative ceiling; deploy A22
- `try_unblock_when_ready.ps1` only for stretch data drops

Historical unblock recipes below.

---
# UNBLOCK_HARD_BLOCKS (ml-cpv-research)

Updated: 2026-10-18T11:42:59.723666+00:00

## Question/Goal
How to reopen G-PED / G-LAT / G-WX without violating locked A4 thr, protocol contracts, or inventing rain/fog data?

## Evidence status

### Observed (from RIE artifacts)
- Hurt eps (n=5): A4 avoids with `t_warn=None` (kinematics / no-system path); A8/A10 warn in `cross` at GT TTC ~0.57–1.37 s while CF uses reaction_s=1.2 → net McNemar hurt.
- Silent eps (n=6): A4 and person-cue arms both silent; person fused range often missing (`CUE_DISAGREEMENT`).
- A11–A13 (decreasing GC / track age / fused-or-GC): holdout worse than A4 (A11 0.14 vs 0.57).
- G-LAT: `nvidia-smi -lgc` permission denied (admin).
- G-WX prior note: pack has ClearNoon/ClearNight only; `weather_adverse=True` means ClearNight, **not** rain/fog (`sensitivity_weather_note_v1.json`).

### Established
- Late warning relative to reaction delay cannot improve CF avoid and can degrade trajectories under fixed brake model (kinematic fact + our CF definition).
- FINAL latency claims need controlled clocks (project RT-01 discipline).

### Assumption
- Unlocking G-PED offline requires either (a) suppress too-late warns, or (b) change upstream fusion for person class, or (c) change ped metric to warn-quality not CF-avoid.

### Speculation
- Runtime fusion preferring `ground_contact` for `broad_class=person` when cues disagree would recover silent leads (needs code change in ranging pipeline, not only `rules.py`).

## Unblock paths

### G-PED (priority)
1. **A14 (this run):** person GC + cross + decreasing, but **suppress warn if est TTC < reaction_s (1.2)** so CF never acts on hopeless late onsets. Hypothesis: remove hurt mode without needing early detection.
2. **Upstream fusion (next scope):** person-class cue arbitration in track_range_risk producer — out of pure rules loop; track as G-PED-RUNTIME.
3. **Metric disclose:** report ped as A4≡A0 avoid without warn vs warn-conditional avoid separately (claim hygiene, not a solver).

### G-LAT
1. One elevated admin PowerShell: `nvidia-smi -lgc <min>,<max>` then re-run `benchmark_latency.py` → FINAL.
2. Interim claim: `OPERATIONAL_UNBOUNDED` stamp (not FINAL) — disclosure only.
3. Windows High Performance + AC power without -lgc still NOT_FINAL per protocol.

### G-WX
1. **Reopen as lighting cells:** ClearNoon vs ClearNight stratification on existing sensitivity grid (done below) — closes lighting proxy, keeps met-weather HARD_BLOCKED until rain/fog capture.
2. New CARLA rain/fog pack — human/data gated.

## Verdict strength
- A14: **Weak→Moderate** after one holdout (below).
- Lighting sensitivity: **Moderate** if sign-hold documented.
- Latency: remains **Hard-blocked** until admin.


## Experiment results (2026-10-18T11:44:08.008549+00:00)

- A14 rate=0.429 vs A4=0.571; established=False; hurt A11=6 -> A14=2; silent_gain=0
- Lighting overall_sign_holds=True
- Next: person fusion runtime for silent-6; admin latency SOP; rain/fog data for met-weather


## A15 runtime fusion deploy (2026-10-18T11:53:35.104435+00:00)
- geometric prefer_ground_on_disagreement shipped
- A15 holdout established=False rate=0.571 vs A4=0.571 silent_gain=0
- coverage silent: [{'episode': 'ep004_PED_ClearNoon_30kmh_0010', 'person_missing_fused': 0, 'filled_via_gc': 0}, {'episode': 'ep005_PED_ClearNight_30kmh_0010', 'person_missing_fused': 1, 'filled_via_gc': 1}, {'episode': 'ep006_PED_ClearNoon_30kmh_0011', 'person_missing_fused': 12, 'filled_via_gc': 12}, {'episode': 'ep007_PED_ClearNight_30kmh_0011', 'person_missing_fused': 16, 'filled_via_gc': 18}, {'episode': 'ep014_PED_ClearNoon_50kmh_0011', 'person_missing_fused': 5, 'filled_via_gc': 5}, {'episode': 'ep015_PED_ClearNight_50kmh_0011', 'person_missing_fused': 9, 'filled_via_gc': 10}]


## Runtime deploy results (2026-10-18T11:58:32.000194+00:00)
- geometric.prefer_ground_on_disagreement: shipped + tested
- A15 (fusion only): rate=0.571 vs A4=0.571 silent_gain=0 EST=False
- A16 (+ego corridor): rate=0.571 silent_gain=0 EST=False — lead unlocks but scale-TTC None
- A17 (+kinematic TTC+late suppress): rate=0.429 silent_gain=0 EST=False — warns on ep006/007 but CF still misses
- G-LAT: still HARD_BLOCKED (no admin)
- G-WX met-weather: still needs rain/fog pack
- Remaining ped blocker: ep004/005/014/015 lack usable person tracks; CF reaction 1.2s vs late warn

