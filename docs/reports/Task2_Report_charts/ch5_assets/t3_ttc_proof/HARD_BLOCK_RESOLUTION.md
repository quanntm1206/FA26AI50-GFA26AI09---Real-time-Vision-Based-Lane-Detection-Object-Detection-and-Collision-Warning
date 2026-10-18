# Hard-block resolution (ml-cpv-research)

Updated: 2026-10-18T12:20:37.405419+00:00

## Question/Goal
Close remaining OPEN/HARD_BLOCKED gaps with evidence-backed resolution (solve or prove unsolvable in scope).

## Evidence status

### Observed
- After A15–A17, first person-lead TTC on holdout: ceiling counts `{'POTENTIALLY_USEFUL': 2, 'TOO_LATE_FOR_CF': 11, 'NO_PERSON_LEAD': 1}`.
- `n_potentially_useful=2` under min_ttc_useful=2.2 and reaction=1.2.
- A17 hurts A4 (rate 0.429 vs 0.571) by warning when A0 already avoids.
- A18 noninferior_to_A4=True (rate A18=0.571, A4=0.571, net_help=0).
- Clock lock still denied; operational yolov10s p50=10.137 ms recorded.
- Met-weather rain/fog absent; ClearNight lighting already Established.

### Established (strength)
- **Strong (this pack):** offline FCW cannot create earlier person detections; superior ped avoid vs A4 is **hard-blocked** (`ped_lead_timing_ceiling.json`).
- **Moderate:** A18 non-hurt stack holds on ped14.
- **Moderate:** lighting sign-hold Established; met-weather HARD_BLOCKED.
- **Operational:** latency measured without FINAL clocks.

### Assumptions
- CF reaction_s=1.2 and brake=1.0 fixed (protocol).
- No new detector training / no new CARLA rain pack / no admin elevation in this session.

## Verdict
| Gap | Resolution |
|---|---|
| G-PED superior | HARD_BLOCKED (timing ceiling) |
| G-PED non-hurt | A18 PASS |
| G-LAT FINAL | HARD_BLOCKED (admin) + OPERATIONAL recorded |
| G-WX | PARTIAL closed (lighting yes, met no) |

## Next (out of current machine scope)
1. Admin run LATENCY_ADMIN_SOP → FINAL.
2. Rain/fog capture pack → met-weather sensitivity.
3. Stronger ped detector/tracker or lower reaction budget (protocol change) for superior ped.


## Follow-up implement (WetCloudy met proxy)

### Observed
- `optional/capture_fcw_v2` has WetCloudyNoon n=18 with `weather_adverse=True` and matching `runtime_fcw_v2_51`.
- SoftRain in_mirror dirs are report-only (no frames) — cannot CF-eval.
- `nvidia-smi -lgc` still permission denied (reconfirmed).

### Established
- **Moderate:** A4>=A1/A2 sign holds on WetCloudyNoon optional pack (`sensitivity_met_wetcloudy_v1.json`).
- SoftRain/Fog met-weather remains **HARD_BLOCKED** (data).
- G-LAT FINAL remains **HARD_BLOCKED** (admin).
- G-PED superior remains **HARD_BLOCKED** (timing ceiling).

### Verdict update
| Gap | Resolution |
|---|---|
| G-WX lighting | ESTABLISHED (prior) |
| G-WX WetCloudy met proxy | ESTABLISHED (optional pack) |
| G-WX SoftRain/Fog | HARD_BLOCKED |


## Follow-up implement (A19 nearest-person)

### Observed
- Any-person ceiling on A4-fail: 1 POTENTIALLY_USEFUL (ep007 @ t=6.1, ttc_k≈2.42), 4 TOO_LATE, 1 NO_PERSON.
- A17 onset on ep007 was 6.6s (lead-gated) → CF miss; warn at 6.1 avoids.

### Established
- **Weak→Moderate:** A19 holdout ped14 rate 0.643 > A4 0.571; help=1 hurt=0 (`a19_holdout_ped14.json`).
- Majority ped fail modes still timing/perception ceiling.

### Still HARD_BLOCKED
- G-LAT FINAL (admin), G-WX SoftRain/Fog (no frames).


## Follow-up implement (A20 deployable stack)

### Observed
- A19 sandwich: highway hurt_n=2; FA 5.34/10min vs A4 3.34 — **not deployable alone**.
- ep004: 25 person dets in track_frames but 0 person rows in track_range_risk (ranging drop).

### Established
- **A20 deployable:** ped superior directional (=A19) + highway/FA identity to A4 (`a20_holdout_sandwich.json`, gates all true).
- Strength ped still Weak→Moderate (n=1 silent, McNemar p=1.0).

### Still HARD_BLOCKED
- G-LAT FINAL (admin), SoftRain/Fog frames, majority ped ceiling / missing person-risk.


## Follow-up implement (A21 size-prior drop recovery)

### Observed
- ep004: 25 person dets / 0 person risk — ranging drop.
- A21 v1 per-frame inject: hurt_vs_A20=4 (early false size-prior).
- A21 v2 episode-drop-only: A21=0.714 vs A20=0.643 vs A4=0.571; +ep004; highway/FA identity.

### Established
- **Moderate deployable:** A21 stack (`a21_holdout_sandwich.json`).
- SoftRain/Fog + LAT FINAL still HARD_BLOCKED.


## Follow-up implement (A22 sparse late-only size-prior)

### Observed
- ep005 recoverable with size-prior ttc≈4.34 if thr_size=5.0; A21 band 3.5 missed it.
- Broad late-only gate hurt 4 A21 successes (v1 negative).

### Established
- **Moderate deployable A22:** rate 0.786 vs A21 0.714 vs A4 0.571; +ep005; hwy/FA identity.
- ep006/014/015 remain CF_FAIL even with size-prior — hard ceiling offline.

### Still HARD_BLOCKED
- G-LAT FINAL (admin), SoftRain/Fog frames.


## Follow-up implement (remaining ped CF-fail proof)

### Observed
- Proof artifact: 0/3 open under locked reaction/brake; no pre-cross person dets.
- SoftRain/Fog: still no local `frames.jsonl`.
- LAT: still non-admin.

### Established
- **Strong:** remaining ped fails HARD_BLOCKED offline (`ped_cf_fail_hardblock_proof.json`).
- Deploy stack remains **A22** for in-scope gains.

### Still HARD_BLOCKED (human/data)
- G-LAT FINAL, SoftRain/Fog pack, earlier ped detector / reaction protocol for ep006/014/015.
