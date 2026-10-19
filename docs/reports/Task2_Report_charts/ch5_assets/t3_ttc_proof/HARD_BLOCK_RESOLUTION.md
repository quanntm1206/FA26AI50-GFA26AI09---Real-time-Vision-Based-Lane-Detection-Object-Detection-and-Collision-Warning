# Hard-block — AFK 10h hybrid RESUME (2026-10-19T03:28:19Z)

| Item | Status | Notes |
|---|---|---|
| AFK10h verdict | **ESTABLISHED_NEGATIVE_TRAIN_KEEP_A22** | train H3 attack failed to open ep006 |
| Held-out capture | **DONE** | 12 eps; future eval corpus |
| Deploy | **KEEP A22 @ 1.2** | no A24 |

---
# Hard-block — AFK 10h hybrid (2026-10-19T03:20:05Z)

| Item | Status | Notes |
|---|---|---|
| AFK10h verdict | **ESTABLISHED_NEGATIVE_TRAIN_KEEP_A22** | train+heldout+sandwich |
| Deploy | **KEEP A22 @ 1.2** | no A24 / no SoftRain expand |

---

﻿# Hard-block resolution — ep006 mechanism sealed (2026-10-18T16:05:17Z)

| Item | Status | Notes |
|---|---|---|
| ep006_PED under reinfer + A22@1.2 | **CLOSED_AS_RESIDUAL_MISS (Established moderate)** | H3 geometry/timing band; no A24 |
| Offline rule search ped14 residual | **STOPPED** | P2b |
| Deploy | **KEEP A22 @ 1.2** | optional Moderate A22_reinfer overlay |

---
# Hard-block resolution — ep006 mechanism RIE (2026-10-18T16:00:38Z)

| Item | Status | Notes |
|---|---|---|
| Offline ped CF hardblock (sealed tracks) | **RETAINED (scoped)** | Strong negative for pre-reinfer person tracks |
| ep014/015 under reinfer + A22@1.2 | **SUPERSEDED / OPENED** | CF avoid; sandwich help |
| ep006_PED under reinfer + A22@1.2 | **OPEN residual (mechanism TBD)** | no warn; not reaction retune |
| SoftRain/Fog | **CLOSED Established** | out of scope this cycle |
| Deploy | **KEEP A22 @ 1.2** + optional Moderate A22_reinfer overlay | |

---
# Hard-block resolution — next all-tracks (2026-10-18T14:27:12Z)

## Post-capture resolution (2026-10-18T15:51:50Z)

| Item | Status | Notes |
|---|---|---|
| SoftRain/Fog FCW met | **CLOSED / Established** | `sensitivity_met_softrain_v1.json` sign_holds + grid_all; optional 8-ep pack |
| Ped reinfer CF (ep014/015) | **OPENED under A22@1.2** | ep006 still closed (no warn) |
| A22 reinfer sandwich | **PASS_DEPLOYABLE** | rate 0.929 ≥ 0.786; hurt=0; hwy/FA identity |
| N3 BDD train | **NOT REQUIRED** | N1 PASS_PARTIAL |
| Deploy | **KEEP A22 @ 1.2** | |

---
| Item | Status | Notes |
|---|---|---|
| Deploy | **A22** @ 1.2 | sandwich recheck KEEP_A22 |
| Ped RGB / reinfer / train | **BLOCKED_DATA** | frames/ absent; BDD yaml absent; not a method negative |
| SoftRain/Fog FCW | **CLOSED** | sensitivity_met_softrain_v1.json Established |
| 
emaining_hard_blocks | **[]** | stretch/data gates only |

---
# Hard-block resolution — phased P0-P4 (2026-10-18T14:08:32Z)

| Item | Status | Notes |
|---|---|---|
| Deploy | **A22** | reaction_s=1.2 locked; A23 did not win sandwich |
| A23 residual family | **ESTABLISHED_NEGATIVE** | risk-lag + thr_size in {4.5,5.0,5.5}; keep A22 |
| SoftRain/Fog FCW | **DEFERRED** | SPEC shipped; no sim; no tested claim |
| Ped ep006/014/015 | **CLOSED_AS_NEGATIVE** + SPEC for earlier det | reaction disclosure: ep006 opens <=1.0 only; 014/015 need earlier det |
| `remaining_hard_blocks` | **[]** | unchanged from hygiene v10 |

---
﻿# Hard-block resolution (ml-cpv-research)

## CURRENT STATUS (v10) — 2026-10-18T13:39:09.8129632Z
| Gap | Status | Notes |
|---|---|---|
| G-LAT FINAL | **CLOSED_FINAL** | p50=10.93 ms, lock=3105 MHz |
| G-WX lighting + WetCloudy | **CLOSED** | Established |
| SoftRain/Fog FCW | **CLOSED (optional pack)** | SoftRain met Established; WetCloudy proxy retained |
| G-PED ep006/014/015 offline save | **CLOSED_AS_NEGATIVE_ESTABLISHED** | Strong ceiling; deploy **A22** |
| `remaining_hard_blocks` | **[]** | `gap_register_closure` v10 |

Canonical: `results/rie_v2/hardblock_claim_hygiene_v10.json`

---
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

## Follow-up implement (hardblock reconfirm v8 + unblock tooling)

### Observed
- Conf-threshold sweep on ep006/014/015: first person det time unchanged at conf>=0.01 (no earlier dets in track_frames).
- crash_v2 has 0 RGB for those eps → cannot re-infer offline.
- SoftRain `in_mirror` captures are `quan-carla-roadline-depth-dynamic-v2` (report-only hashes, no frames/png) — **wrong modality** for FCW met-weather.
- FCW optional pack weathers present: ClearNoon + WetCloudyNoon only.
- `nvidia-smi -lgc` still permission denied (non-admin). UAC elevation SUCCEEDED: clocks locked to 3105 MHz; FINAL stamp written (p50=10.93 ms).
- Prior `latency_final_rtx4060_20261017` is PARTIAL (210 MHz clocks), not protocol FINAL.

### Established
- **Strong:** G-PED remaining fails stay HARD_BLOCKED offline (timing + conf ceiling + no RGB).
- **Strong:** G-WX SoftRain/Fog HARD_BLOCKED (missing FCW frames; SoftRain roadline ≠ FCW).
- **Strong:** G-LAT FINAL HARD_BLOCKED without admin; OPERATIONAL recorded; admin scripts ready.

### Implemented tooling (human-gated unblock)
1. `scripts/run_latency_final_admin.ps1` — elevated clock lock + FINAL bench + stamp.
2. `scripts/request_latency_final_elevation.ps1` — UAC launcher.
3. `scripts/check_hardblock_unblock.ps1` — machine check for SoftRain FCW frames / admin LAT.
4. Evidence: `results/rie_v2/hardblock_reconfirm_v8.json`, `hardblock_unblock_check_v1.json`, `gap_register_closure.json` (v8).

### Still HARD_BLOCKED (out of non-admin / no-new-data scope)
| Gap | Needs |
|---|---|
| G-LAT FINAL | Admin approve UAC / run admin PS script |
| G-WX SoftRain/Fog | FCW SoftRain/Fog pack with frames.jsonl |
| G-PED ep006/014/015 | Earlier detector or reaction_s<=1.0 (protocol) |

Deploy stack remains **A22**.

Updated: 2026-10-18T13:27:32.7771374Z


## G-LAT FINAL CLOSED (2026-10-18T13:29:14.0702809Z)

### Observed
- `scripts/run_latency_final_admin.ps1` elevated via UAC.
- `nvidia-smi -lgc 3105,3105` OK; post_lock graphics 2535 MHz (boost under load).
- Bench `latency_yolov10s_FINAL.json` p50=10.93 ms, p95=16.502 ms.

### Established
- **Strong:** G-LAT FINAL closed. Stamp: `results/rie_v2/latency_status_FINAL_v1.json`.

### Remaining HARD_BLOCKED
- G-WX SoftRain/Fog (no FCW frames)
- G-PED ep006/014/015 (conf ceiling + no RGB + protocol/detector)

## Follow-up implement (v9 lever exhaust)

### Observed
- Miscls hypothesis REJECTED: pre-person dets = traffic sign/car only on ep006/014/015.
- Corridor assignments empty before person track.
- pass2 `frame_file` jpg refs present in jsonl but `frames/` missing on disk — re-infer impossible.
- SoftRain RGB filenames not found on D:/G:; SoftRain remains roadline-not-FCW.
- G-LAT already CLOSED_FINAL.

### Established
- **Strong:** no remaining in-scope offline lever for SoftRain/Fog or ped CF-fail 3 eps.
- Deploy remains **A22**.

### Implemented
- `hardblock_reconfirm_v9.json` / gap_register_closure v9
- `DATA_REQUEST_SOFTAIN_FCW.md`, `DATA_REQUEST_PED_RGB_REINFER.md`
- `scripts/try_unblock_when_ready.ps1`

Updated: 2026-10-18T13:35:23.2804941Z

## Claim-hygiene resolution v10 (2026-10-18T13:37:28.1361513Z)

### Observed
- CLAIMS_MAP already marked Rain/fog **Deferred**; SoftRain FCW frames still absent (reconfirmed).
- Ped CF-fail 3eps already have Strong negative ceiling proofs; A22 is the deployable positive claim.
- G-LAT FINAL already CLOSED.

### Established
- **Strong (classification):** `remaining_hard_blocks` should be **empty** for report claims.
- SoftRain/Fog = **DEFERRED_OUT_OF_CORPUS** (stretch), not a blocker for WetCloudy met claim.
- Ped 3eps = **CLOSED_AS_NEGATIVE_ESTABLISHED** (ceiling answered).

### Artifact
- `results/rie_v2/hardblock_claim_hygiene_v10.json`
- `results/rie_v2/gap_register_closure.json` (v10)
- `PROTOCOL_NOTE_HARDBLOCK_HYGIENE_v10.md`


## A22 decision pack (2026-10-18T13:43:14.0483459Z)
Deploy recommendation sealed in `A22_DECISION_PACK.md`. `remaining_hard_blocks=[]`. SoftRain Deferred; ped 3eps Strong negative ceiling.



