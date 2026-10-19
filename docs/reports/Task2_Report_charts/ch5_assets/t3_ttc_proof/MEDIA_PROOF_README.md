# MEDIA / PROOF README — frame-cut cookbook for report agents

**Audience:** agents drafting §4.11 / TTC–FCW proof narrative.  
**Purpose:** pick **exact** preview JPGs / MP4s for figures — no guessing.  
**Upload mode:** previews + video only (not raw `frames/`).  
**Fidelity:** schema-compatible CARLA **0.9.16 Town04 regeneration** — **not** bit-identical originals.

---

## 1. Provenance pins

| Item | Value |
|---|---|
| Git branch | `exp/ttc-proof` |
| Key commits | `24591d6` (AFK hybrid), `6b00357` (media upload) |
| Drive run id | `20261019T033940Z` |
| Drive root | `G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\` |
| Local twin | `D:\adas_rtx4060\ttc_proof\media\carla_20261019T033940Z\` |
| Upload manifest | `results/rie_v2/carla_media_upload_latest.json` (95 files) |
| Repo mirror of this guide | `MEDIA_PROOF_README.md` (this file) |

When handing off to Word/LaTeX, paste the **absolute Drive path** for each figure.

---

## 2. Pack inventory

| Pack folder | Episodes | Report use |
|---|---|---|
| `ped_fail/` | `ep006_PED_*`, `ep014_PED_*`, `ep015_PED_*` | Residual miss / reinfer overlay |
| `softrain_fog/` | `ep000`–`ep007` CCR SoftRain/HardRain/Fog | Weather met sensitivity (**Established**) |
| `ped_heldout/` | `epH01`–`epH12` | Held-out regen corpus (disclose; **not Strong**) |

Per episode folder contents:

- `preview_0_<frame>.jpg` — **start**
- `preview_1_<frame>.jpg` — **mid** (default single still)
- `preview_2_<frame>.jpg` — **end**
- `<episode>.mp4` — full clip
- Pack strip: `*_montage.jpg`

---

## 3. Claim map (current — overrides stale §4.11 SoftRain “Deferred”)

| Claim | Status | Evidence |
|---|---|---|
| Deploy **A22 @ reaction_s=1.2** | Established (**Moderate**) | `A22_DECISION_PACK.md`, `a22_decision_pack_v1.json` |
| SoftRain/Fog met sign_holds | **Established** | `results/rie_v2/sensitivity_met_softrain_v1.json` |
| A22_reinfer overlay | **Moderate** | `a22_reinfer_holdout_sandwich_v1.json` |
| ep006 under A22@1.2 + reinfer | **Established residual miss (H3)** | `ep006_mechanism_decision_pack_v1.json`, `PROTOCOL_NOTE_EP006_MECHANISM.md` |
| AFK10h yolov10s finetune opens ep006 | **Established-negative keep A22** | `afk10h_hybrid_decision_pack_v1.json` |
| Offline hardblock ep014/015 @1.2 | **Superseded under reinfer** (014/015 open); ep006 still closed | `ped_reinfer_cf_merge_v1.json` |

**Do not claim:** bit-identical RGB; SoftRain Deferred; Strong A22; A24 solved ep006; silent reaction retune.

---

## 4. Timing rule (locked)

- Capture `dt = 0.1 s`; backfill MP4 `fps = 10`.
- Source frame file `NNNNNN.jpg` ⇒ **`t_s ≈ N × 0.1`**.
- Preview indices always **start / mid / end** of that episode’s JPG list.

Example: `preview_1_000041.jpg` ⇒ frame 41 ⇒ **t ≈ 4.1 s**.

---

## 5. Frame-cut cookbook — figure catalog

**Path roots**

- Drive: `G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\`
- Local: `D:\adas_rtx4060\ttc_proof\media\carla_20261019T033940Z\`

Concatenate root + relative path below.

| Fig ID | Role | Relative path | t_s (s) |
|---|---|---|---|
| **F1** | Ped residual overview strip | `ped_fail/ped_fail_montage.jpg` | — |
| **F2a** | ep006 start (approach) | `ped_fail/ep006_PED_ClearNoon_30kmh_0011/preview_0_000000.jpg` | ≈ 0.0 |
| **F2b** | ep006 mid (H3 / size-prior band) | `ped_fail/ep006_PED_ClearNoon_30kmh_0011/preview_1_000041.jpg` | ≈ 4.1 |
| **F2c** | ep006 late (near collision) | `ped_fail/ep006_PED_ClearNoon_30kmh_0011/preview_2_000081.jpg` | ≈ 8.1 |
| **F2v** | ep006 motion | `ped_fail/ep006_PED_ClearNoon_30kmh_0011/ep006_PED_ClearNoon_30kmh_0011.mp4` | full; still@4.1 = frame 41 |
| **F3a** | ep014 mid (reinfer CF open) | `ped_fail/ep014_PED_ClearNoon_50kmh_0011/preview_1_000029.jpg` | ≈ 2.9 |
| **F3b** | ep014 end | `ped_fail/ep014_PED_ClearNoon_50kmh_0011/preview_2_000058.jpg` | ≈ 5.8 |
| **F4a** | ep015 mid (night, CF open) | `ped_fail/ep015_PED_ClearNight_50kmh_0011/preview_1_000030.jpg` | ≈ 3.0 |
| **F4b** | ep015 end | `ped_fail/ep015_PED_ClearNight_50kmh_0011/preview_2_000058.jpg` | ≈ 5.8 |
| **F5** | Weather met overview strip | `softrain_fog/softrain_fog_montage.jpg` | — |
| **F5a** | SoftRainNoon exemplar | `softrain_fog/ep000_CCRs_SoftRainNoon_30kmh_mkz_2020/preview_1_000030.jpg` | ≈ 3.0 |
| **F5b** | FoggyNoon exemplar | `softrain_fog/ep006_CCRs_FoggyNoon_30kmh_mkz_2020/preview_1_000030.jpg` | ≈ 3.0 |
| **F6** | Held-out corpus strip | `ped_heldout/ped_heldout_montage.jpg` | — |
| **F6a** | Held-out ClearNoon | `ped_heldout/epH01_PED_ClearNoon_30kmh_s17/preview_1_000035.jpg` | ≈ 3.5 |
| **F6b** | Held-out WetCloudy | `ped_heldout/epH05_PED_WetCloudyNoon_30kmh_s17/preview_1_000035.jpg` | ≈ 3.5 |
| **F6c** | Held-out ClearNight | `ped_heldout/epH03_PED_ClearNight_30kmh_s17/preview_1_000035.jpg` | ≈ 3.5 |

**Default:** if only **one** still per episode fits the page, use **`preview_1` (mid)**.

### 5.1 Absolute Drive path examples (copy-paste)

```text
G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\ped_fail\ep006_PED_ClearNoon_30kmh_0011\preview_1_000041.jpg
G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\softrain_fog\ep000_CCRs_SoftRainNoon_30kmh_mkz_2020\preview_1_000030.jpg
G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\ped_heldout\epH01_PED_ClearNoon_30kmh_s17\preview_1_000035.jpg
```

### 5.2 Still from MP4 (fallback only)

Prefer existing `preview_*.jpg`. If missing:

```text
ffmpeg -ss <t_s> -i <episode>.mp4 -frames:v 1 fig_<id>.jpg
```

Example (ep006 mid):

```text
ffmpeg -ss 4.1 -i "G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\ped_fail\ep006_PED_ClearNoon_30kmh_0011\ep006_PED_ClearNoon_30kmh_0011.mp4" -frames:v 1 fig_F2b.jpg
```

### 5.3 Caption templates

- **F2a–c / F2v:** `ep006_PED ClearNoon 30 km/h (CARLA regen). Frames t ≈ 0.0 / 4.1 / 8.1 s. Residual miss under deploy A22 @ reaction_s=1.2 (mechanism H3 TTC band). Not bit-identical to lost originals.`
- **F3a–b / F4a–b:** `ep014 / ep015 under A22 + yolov10s reinfer overlay — CF avoid opens at reaction_s=1.2 (Moderate; regen corpus).`
- **F5 / F5a–b:** `SoftRain/Fog FCW CCR pack — met sensitivity Established (sign_holds). Lead is vehicle CCR, not PED. Do not confuse softrain ep006_CCRs_* with ped ep006_PED_*.`
- **F6 / F6a–c:** `Held-out PED regen episodes (epH*). Schema-compatible evidence corpus for future eval; do not upgrade claim strength to Strong.`

### 5.4 Anti-confusion rules

1. **`ep006_PED_ClearNoon_30kmh_0011` ≠ `ep006_CCRs_FoggyNoon_30kmh_mkz_2020`** — different packs (`ped_fail` vs `softrain_fog`).
2. Never cite raw work-dir `...\frames\*.jpg` as “uploaded Drive proof”; only paths under the Drive/local media roots above.
3. SoftRain row in older `SECTION_4_11_TTC_PROOF_DRAFT.md` saying **Deferred** is **stale** — current claim is **Established**.

---

## 6. Tables (numbers from JSON, not from media)

| Table | Source JSON |
|---|---|
| Ped14 rates A4 / A22 / A22_reinfer | `results/rie_v2/a22_reinfer_holdout_sandwich_v1.json` |
| AFK10h sandwich gates (`ep006_cf_open=false`, no hurt) | `results/rie_v2/afk10h_hybrid_decision_pack_v1.json`, `a22_reinfer_train_sandwich_v1.json` |
| SoftRain met sign_holds | `results/rie_v2/sensitivity_met_softrain_v1.json` |
| ep006 mechanism | `results/rie_v2/ep006_a22_suppress_trace_v1.json` |

---

## 7. Suggested minimal figure set for a short §4.11

1. **F1** — ped residual strip  
2. **F2b** — ep006 mid (H3)  
3. **F3a** + **F4a** — reinfer opens 014/015  
4. **F5** or **F5a** — weather Established  
5. **F6** — held-out disclose (optional)

---

## 8. Evidence index (under `t3_ttc_proof/`)

- Ledgers: `CLAIMS_MAP.md`, `RIE_LOOP_STATUS.md`, `HARD_BLOCK_RESOLUTION.md`
- Deploy: `A22_DECISION_PACK.md`, `A22_REINFER_DEPLOY_SNAPSHOT.md`
- Mechanism: `PROTOCOL_NOTE_EP006_MECHANISM.md`
- Draft: `SECTION_4_11_TTC_PROOF_DRAFT.md` (refresh SoftRain; use this README for figures)
- Scripts: `scripts/backfill_carla_media.py`, `scripts/run_afk10h_hybrid_v1.py`

---

## 9. Full ped_fail / softrain / heldout preview index (manifest)

### ped_fail

| Episode | n_jpg | preview_0 | preview_1 | preview_2 | mp4 |
|---|---|---|---|---|---|
| ep006_PED_ClearNoon_30kmh_0011 | 82 | `preview_0_000000.jpg` | `preview_1_000041.jpg` | `preview_2_000081.jpg` | yes |
| ep014_PED_ClearNoon_50kmh_0011 | 59 | `preview_0_000000.jpg` | `preview_1_000029.jpg` | `preview_2_000058.jpg` | yes |
| ep015_PED_ClearNight_50kmh_0011 | 58 | `preview_0_000001.jpg` | `preview_1_000030.jpg` | `preview_2_000058.jpg` | yes |

### softrain_fog (all n=60; mid = `preview_1_000030.jpg`)

ep000 SoftRainNoon 30 · ep001 SoftRainNoon 50 · ep002 SoftRainSunset 30 · ep003 SoftRainSunset 50 · ep004 HardRainNoon 30 · ep005 HardRainNoon 50 · ep006 FoggyNoon 30 · ep007 FoggyNoon 50.

### ped_heldout

- 30 km/h eps (`epH01,03,05,07,09,11`): mid `preview_1_000035.jpg` (t≈3.5)
- 50 km/h eps (`epH02,04,06,08,10,12`): mid `preview_1_000030.jpg` (t≈3.0)
