# warn glossary (terms of ch4b_warning.md and appendix_amendments.md)

| term | definition | first file |
|---|---|---|
| amendment N | numbered, pre-registered change in `app_fps_protocol_v1.json` (key `amendment_N`); rule and gate are written before the first number. `amendment_39` (parent) and `amendment_40` are absent from the file | ch4b_warning.md |
| onset | moment the lead's warning level rises from 0 to at least 1 | ch4b_warning.md |
| level 1 / level 2 (audible) | visual warning at TTC <= 2.7 s / audible warning at TTC <= 1.5 s | ch4b_warning.md |
| valid / invalid onset | IVBSS definition: a vehicle is in the actual or intended forward path (valid) or not (invalid); extra flag whether a threat developed | ch4b_warning.md |
| valid threat lost | a labelled real threat whose onset is removed by a gate | ch4b_warning.md |
| pessimistic / optimistic counting | unlabelled onsets counted invalid / counted neutral | ch4b_warning.md |
| nuisance | optional flag (amendment 75d): valid warning that was unnecessary (lead far, not closing) | ch4b_warning.md |
| PPV (alarm) | valid / (valid + invalid) warnings; strict PPV also counts neutral labelled onsets | ch4b_warning.md |
| LOSO | leave-one-segment-out selection over the 11 A73 test segments; gate score = invalid removed - 10 x valid threats lost | ch4b_warning.md |
| ABBA | on-device order A1, B1, B2, A2 (A default, B candidate), battery, cool-down before each run | ch4b_warning.md |
| PASS_conditional | amendment 12c: exactly one failed gate within 5 % relative | appendix_amendments.md |
| S0 | shipped warning stack: V2-M range, EKF-h TTC, on40 gate, geo_hold lead | ch4b_warning.md |
| on40 | gate that ignores leads beyond 40 m (and closing speed above 25 m/s) | ch4b_warning.md |
| S12 | OSM divided-road map gate: blocks a new onset when the road is divided, closing speed exceeds ego speed + m, and lateral speed < 0.5 m/s | ch4b_warning.md |
| B12 | S0 + S12 with m = 2; replay base of amendments 68-73 | ch4b_warning.md |
| S2-S6, S9-S11, S13-S16, S17u/s, S18 | candidate onset gates (speed, required deceleration, braking, looming, standstill, oncoming-left, viewpoint, expansion ratio, range persistence, standstill launch, young-and-far track, miss distance, OSM context, driver reacting) | ch4b_warning.md |
| KLT | Kanade-Lucas-Tomasi optical flow inside the lead box, used as a lateral-motion signal (amendment 62) | ch4b_warning.md |
| H1 | calibrated corridor (camera self-calibration for the lead selection), amendment 68 | ch4b_warning.md |
| ETTC | TTC under constant relative acceleration (amendment 66a) | ch4b_warning.md |
| CAMP | 3-tier inverse-TTC FCW model of Kiefer et al., arms C0 / C1 (amendment 67) | ch4b_warning.md |
| imminent / advisory tier | audible stricter tier / visual tier; owner tier labels of amendment 64 | ch4b_warning.md |
| headway tier (tailgating) | visual tier when range / ego speed <= 0.8 s, speed > 30 km/h, held >= 1.0 s (amendment 70) | ch4b_warning.md |
| H_rider | own height prior of the class "rider" (1.504 m, amendment 73) | ch4b_warning.md |
| LBRAKE, REVEAL, CUTIN, PED | CARLA families of amendment 65: lead hard brake, cut-out reveal, cut-in, pedestrian | ch4b_warning.md |
| CCRs, CCRm, CCRb, MOTO | car-to-car rear stationary / moving / braking, and motorcycle lead, scenario codes of the crash study | ch4b_warning.md |
| LVS, LVM, LVD | NHTSA NCAP FCW scenarios: lead stopped / slower / decelerating | ch4b_warning.md |
| warnable | CARLA episode with at least 2 s between threat start and collision | ch4b_warning.md |
| pass 1 / pass 2 | CARLA capture without ego reaction / with a brake 1.2 s after the first warning | ch4b_warning.md |
| G1, G2, G3 (CARLA) | audible lead >= 1.2 s, level-1 lead >= 2.0 s, pass-2 avoided >= 70 % (amendment 65) | ch4b_warning.md |
| oracle ladder R2 / R1 / R0 | perfect-perception oracle / oracle needing a detected lead within 30 % of the true gap / the app; components d_rule, d_perc, d_est | ch4b_warning.md |
| E4 | closed-loop rule: box-scale TTC < 3.5 s for 2 frames, no range gate, lead lane + strict corridor | ch4b_warning.md |
| R30 | 30 m lead-range gate added to E4 after the false-warning number was known (post-hoc candidate) | ch4b_warning.md |
| REAR_le50 | rear-end cases at or below 50 km/h, the primary closed-loop gate set | ch4b_warning.md |
| cv21c / cv21d | first scored v2.1 run (capture defect) / run after the fix of commit 87ce7f4 | ch4b_warning.md |
| SET_TECH_FAIL | validity verdict of a CARLA set with too many technically invalid episodes (pedestrian maps) | ch4b_warning.md |
| tier A / tier B | external comparison: system's own rule / system's detections through our rule | ch4b_warning.md |
| OURS, NAIVE | shipped pipeline / plain monocular FCW baseline in the same APK (amendment 74) | ch4b_warning.md |
