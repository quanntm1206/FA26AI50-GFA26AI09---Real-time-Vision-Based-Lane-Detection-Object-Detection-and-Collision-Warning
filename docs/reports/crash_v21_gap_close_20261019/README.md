# Crash v2.1 gap-close report pack (2026-10-19)

**Audience:** any agent writing a progress / thesis / slide report who needs **copy-paste numbers** and **exact screenshot targets** without re-mining logs.

**Canonical numbers file (machine-readable):** [`numbers.json`](./numbers.json)  
**Code commit that fixed capture:** `87ce7f4` on branch `cursor/fcw-capture`  
**Gate verdict:** **PASS** (`rear_ok` AND `fa_ok`) under rule **E4 + range gate R = 30 m**


---

## 0. Claim scope (locked — read before writing a report)

| Allowed | Forbidden |
|---|---|
| CARLA Town13 closed-loop **REAR_le50 PASS** (22/22, CP 0.846) | Claiming **A73 / real-video FA** fixed by R=30 |
| FA Town13 **point** estimate ≤1.0 under **E4+R30** on the scored pool (and holdout once measured) | Treating R=30 as frozen protocol JSON |
| PED validity smoke: 40 km/h early_s=0.20 → SET_OK | Claiming **PED avoidance / PED gate PASS** |
| Cite vault negative [[gates on scale-TTC]] — R does not fix A73 FA | Loosening TTC/debounce to chase FA |

Vault draft (pending user apply): `E:\FA26AI71_Quan\artifacts\crash_eval_20261016\vault_drafts\2026-10-19-cv21d-gap-close.md`

## 1. One-paragraph verdict (paste into report)

On 2026-10-19 the crash closed-loop stack recovered from `cv21c` **GATE FAIL** (REAR_le50 **0/22**, FA **1.41**/10 min) to `cv21d` **GATE PASS**: REAR_le50 **22/22** avoided (Clopper-Pearson lower **0.846** >= 0.70), highway pass-2 **34/34** avoided with median ego decel **6.52 m/s^2**, and Town13 FA **0.938**/10 min (<= 1.0) after adding a **30 m** lead-range gate to frozen E4 (TTC < 3.5 s x 2 frames). Root cause of the brake regression was ego **constant-velocity latch** overwriting `VehicleControl(brake)` after cruise; PED map `SET_TECH_FAIL` was a separate **40 km/h walker early-start** gap (smoke 5/5 `SET_OK` after `early_s=0.20`). **Do not claim PED avoidance** — lead warn on cv21b PED remains ~null; full PED re-capture not run.

---

## 2. Headline table (use this, not older summaries)

| Metric | cv21c (broken) | cv21d (this pack) | Gate target |
|---|---:|---:|---|
| REAR_le50 avoid (conservative) | **0 / 22** (0%) | **22 / 22** (100%) | >= 80% |
| REAR_le50 CP lower 95% | 0.00 | **0.846** | >= 0.70 |
| Highway pass-2 avoided (sys_b1.0) | ~0 / 34 (collisions) | **34 / 34** | — |
| Pass-2 ego decel median (m/s^2) | ~0.58 | **6.52** | (smoke used >=5 as H1) |
| Pass-2 n(decel < 0.5) | many | **0** | — |
| FA Town13 (per 10 min) | **1.41** (12 onsets / 85.3 min) | **0.938** (8 onsets / 85.3 min) | <= 1.0 |
| FA CI95 | [0.73, 2.46] | [0.40, 1.85] | point <= 1.0 |
| Overall gate | **FAIL** | **PASS** | both rear + FA |

**Rule under the PASS claim**

| Knob | Value | Notes |
|---|---|---|
| TTC threshold | 3.5 s | **Frozen** (E4) |
| Debounce | 2 frames | **Frozen** |
| React delay | 1.2 s | brake at `t_warn + 1.2` |
| Brake command | 1.0 | variant `sys_b1.0` |
| Lead | lane + corridor-strict | unchanged |
| **Range gate R** | **30 m** | **Amendment candidate** — not a protocol JSON edit; chosen as minimal change that brings FA <= 1.0 |

Source of truth on disk:  
`E:\FA26AI71_Quan\artifacts\crash_eval_20261016\cv21d_summary.json`  
Marker: `...\AUTOPILOT6_DONE.txt`

---

## 3. What broke, what we fixed (for methods / discussion)

### 3.1 Pass-2 brake ineffective (primary — REAR fail)

- **Observation (cv21c / cv21b pass-2):** collisions ~96/99 class failure; measured decel median ~**0.58** m/s^2. Oracle schedules also failed → not warn-too-late alone.
- **Root cause:** after constant-velocity cruise, pass-2 only called `_disable_cv(ego)` when `warmup_active`. CV kept holding speed → brake ~0.
- **Fix (in `scripts/risk/carla_fcw_capture.py`, commit `87ce7f4`):**
  1. Always `_disable_cv(ego)` when applying brake schedule.
  2. When a brake schedule is set, **never arm ego CV** in pass-2 cruise/warmup/shadow paths.
- **Evidence chain:** P0 smoke 3/3 avoid (decel ~4); P1c 12/12; P2 22/22 REAR; P3 re-pass2 with R=30 schedules still 22/22.

### 3.2 FA above 1.0 / 10 min

- Baseline Town13 FA (same clips): **1.41**/10 min, **11/12** false onsets were FOLLOW.
- Offline ablation (`p3_fa_ablation.json`): keep thr=3.5, debounce=2; add **R=30** → **0.938**/10 min (8 onsets).
- Chosen over R=20 to stay **minimal** vs E4 (R=20 also FA-OK but tighter).
- **Crash schedules rebuilt** with R=30 (`p3_sched_sys_b1.0_R30.json`); 11/22 REAR eps shifted later brake times → **must** re-pass2 (done: still 22/22).

### 3.3 PED validity SET_TECH_FAIL

- All invalids = `ped_impact_lateral_error`, **only at 40 km/h** (10–12 / 48 per map).
- Mechanism: `ped_trigger_early_s` jumped from 0.35 (<40 km/h) to 0.0 (>=40); walker late → CPNA error +0.30…0.38 m (tol 0.3).
- Fix: band **35–45 km/h → early_s = 0.20**.
- Smoke (town01, 5x40 km/h): **5/5 SET_OK**, errs <= 0.065 m.
- **Still open:** almost all PED `t_warn_s = null` on cv21b scores (lead/corridor). Validity smoke != PED gate claim. Full PED re-capture **not** done.

---

## 4. Screenshot / figure checklist (do this, in this order)

Pass-2 captures for cv21d were run with `no_images=True` → **no JPGs under**  
`D:\FA26AI71_crash\cv21d_p3_highway_sys_b1.0_R30\frames\`.  
Use **pass-1 JPGs** for scene context + **plots from pass-2 `frames.jsonl`** for braking proof.

### Figure A — Gate headline (table, not photo)

Reproduce section 2 table. Caption: Crash v2.1 amendment_6 gate: cv21c FAIL → cv21d PASS under E4+R30.

### Figure B — Scene stills (camera JPGs from pass-1)

Root: `D:\FA26AI71_crash\cv21b_highway_p1\frames\<episode>\`

| Slide / fig | Episode folder | Suggested frame | Why |
|---|---|---|---|
| B1 low-speed CCR | `ep000_CCRs_ClearNoon_10kmh_charger_2020_ov100` | mid approach (~55% into folder) | slow rear-end geometry |
| B2 50 km/h CCR | `ep050_CCRs_ClearNoon_50kmh_charger_2020_ov50` | mid approach | main REAR_le50 hero |
| B3 CCRm | `ep095_CCRm_ClearNoon_30kmh_c3_ov-50` | mid approach | moving lead |
| B4 CCRb | `ep140_CCRb_ClearNoon_50kmh_charger_2020_g40_a6_ov50` | mid approach | braking lead |
| B5 MOTO | `ep144_MOTO_ClearNoon_10kmh_zx125_ov50` | mid approach | motorcycle family |

**How to pick a JPG quickly (PowerShell):**

```powershell
$dir = "D:\FA26AI71_crash\cv21b_highway_p1\frames\ep050_CCRs_ClearNoon_50kmh_charger_2020_ov50"
$jpgs = Get-ChildItem $dir -Filter *.jpg | Sort-Object Name
$jpgs[[int]($jpgs.Count * 0.55)].FullName   # ~mid approach
```

Overlay text on the slide (not burned into the JPG): episode id, ego km/h, family, "pass-1 no-reaction capture (visual context)".

### Figure C — Braking proof (REQUIRED — this is the fix evidence)

### Pre-rendered Figure C (in this pack)

Already generated under [igures/](./figures/) (speed + gap vs time, brake line):

- igures/fig_C_ep050_brake.png — **prefer this** for the main rear-end slide
- igures/fig_C_ep140_brake.png
- igures/fig_C_ep095_brake.png
- igures/fig_C_ep000_brake.png
- igures/fig_C_ep144_brake.png

Regenerate: `python docs/reports/crash_v21_gap_close_20261019/make_fig_C_brake_plots.py` (needs local `frames.jsonl`).


Data: `D:\FA26AI71_crash\cv21d_p3_highway_sys_b1.0_R30\frames.jsonl`  
Filter `episode == <hero>` (heroes also listed in `numbers.json`).

Plot two panels (or one dual-axis):

1. **Ego speed (km/h) vs `t_s`** — vertical line at `t_brake_s`.
2. **Gap `gt_gap_m` vs `t_s`** — annotate `min_gap_m` from result row.

| Hero episode | t_brake_s (R30) | min_gap_m | decel m/s^2 |
|---|---:|---:|---:|
| `ep050_CCRs_ClearNoon_50kmh_charger_2020_ov50` | 6.5 | 40.34 | 11.66 |
| `ep140_CCRb_ClearNoon_50kmh_charger_2020_g40_a6_ov50` | 13.3 | 40.02 | 16.69 |
| `ep095_CCRm_ClearNoon_30kmh_c3_ov-50` | 20.3 | 53.34 | 11.53 |
| `ep000_CCRs_ClearNoon_10kmh_charger_2020_ov100` | 35.0 | 20.48 | 3.67 |
| `ep144_MOTO_ClearNoon_10kmh_zx125_ov50` | 28.0 | 40.58 | 3.92 |

Minimal plot snippet:

```python
import json, matplotlib.pyplot as plt
from pathlib import Path
EP = "ep050_CCRs_ClearNoon_50kmh_charger_2020_ov50"
T_BRAKE = 6.5
rows = [json.loads(l) for l in Path(r"D:/FA26AI71_crash/cv21d_p3_highway_sys_b1.0_R30/frames.jsonl")
        .read_text(encoding="utf-8").splitlines() if EP in l]
t = [r["t_s"] for r in rows]
v = [r["gt_speed_mps"] * 3.6 for r in rows]
g = [r["gt_gap_m"] for r in rows]
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
ax[0].plot(t, v); ax[0].axvline(T_BRAKE, ls="--"); ax[0].set_ylabel("ego km/h")
ax[1].plot(t, g); ax[1].axvline(T_BRAKE, ls="--"); ax[1].set_ylabel("gap m"); ax[1].set_xlabel("t_s")
fig.suptitle(EP + " — pass2 R30 (cv21d)")
fig.savefig("fig_C_ep050_brake.png", dpi=150)
```

**Optional contrast:** same plot from a broken-era pass-2 if traces exist; else cite P0 (decel 0.58 → ~4–6.5) in text — do not invent images.

### Figure D — FA before/after

- Before: **1.41** / 10 min (12 onsets, 85.3 min) — E4, no R
- After: **0.938** / 10 min (8 onsets) — E4 + **R=30**
- Breakdown after: FOLLOW 7, CUTIN 1, ADJPASS 0

Numbers + bars are enough; no FA camera required.

### Figure E — PED validity (optional, honesty)

| Claim allowed | Claim forbidden |
|---|---|
| 40 km/h CPNA lateral invalids fixed in smoke (5/5 SET_OK, early_s=0.20) | PED gate PASS / pedestrians avoided |
| Speed-band error table from `p4_rootcause.json` | Using cv21b PED avoid rates as current |

### Figure F — Control-path diagram (1 figure)

Boxes: warn (E4+R30) → `t_brake = t_warn+1.2` → `_disable_cv` → `VehicleControl(brake=1)` every tick. Annotate: bug was CV re-hold after cruise.

---

## 5. Report section map (what to write where)

| Report section | Paste from |
|---|---|
| Abstract / main results | §1 paragraph + §2 table |
| Method FCW rule | §2 rule table; protocol `configs/risk/crash_v21_test_highway.json` + amendment_6 |
| Closed-loop eval | Pass-1 no reaction → pass-2 brake schedule; Town13; REAR_le50 = CCRs/m/b + MOTO* with ego <=50 km/h |
| Results rear-end | 22/22, CP 0.846, 34/34 highway, decel 6.52 |
| Results FA | 0.938/10 min; R=30; FOLLOW-dominated |
| Ablation / bugfix | §3.1 CV latch; §3.2 R=30; do not loosen TTC |
| Pedestrian | §3.3 + open items — negative / incomplete |
| Limitations | FA CI upper > 1; PED lead warn; R=30 candidate not frozen protocol file; no_images on pass-2 |
| Reproduce | §7 |

**Avoid:** saying "FCW too weak" for cv21c — oracle also failed; evidence is brake path.

---

## 6. Artifact index (local paths)

| What | Path |
|---|---|
| Gate summary | `E:\FA26AI71_Quan\artifacts\crash_eval_20261016\cv21d_summary.json` |
| Done marker | `...\AUTOPILOT6_DONE.txt` |
| Pass-2 result rows | `...\p3_result_sys_b1.0_R30.json` |
| R30 schedules | `...\p3_sched_sys_b1.0_R30.json` |
| FA ablation grid | `...\p3_fa_ablation.json` |
| Chosen FA rule | `...\p3_chosen.json` |
| PED rootcause | `...\p4_rootcause.json` |
| PED smoke status | `...\p4_smoke_status.json` |
| Plan | `.claude/plans/crash-v21-gap-close-20261019.md` |
| Pass-2 capture (traces) | `D:\FA26AI71_crash\cv21d_p3_highway_sys_b1.0_R30\` |
| Pass-1 images | `D:\FA26AI71_crash\cv21b_highway_p1\frames\` |
| Broken-era summary | `...\cv21c_summary.json` |
| Code | `E:\wt_cursor_safegap` @ `87ce7f4` |

Large captures are **not** in git. This README + `numbers.json` are.

---

## 7. Reproduce / verify (commands)

```powershell
cd E:\wt_cursor_safegap
$env:PYTHONPATH = "E:\FA26AI71_Quan\envs\carla_eval_py312;E:\wt_cursor_safegap\scripts\risk"
python -m pytest -q tests/risk/test_ego_brake_disables_cv.py tests/risk/test_cv_scale_hold.py

python -c "import json; print(json.load(open(r'E:/FA26AI71_Quan/artifacts/crash_eval_20261016/cv21d_summary.json',encoding='utf-8'))['gate'])"
```

Full pass-2 re-run is hours on CARLA; prefer citing existing `cv21d_summary.json` unless protocol/code changed again.

---

## 8. Do-not-claim / open follow-ups

1. **PED avoidance / PED gate** — not closed; lead warn ~0; full re-capture pending.
2. **Protocol JSON** — not edited; R=30 is a **candidate rule** (`rule_amendment_candidate` in summary).
3. **FA CI** — point estimate passes; upper CI 1.85 still > 1.0 — report honestly.
4. **Town03 FA** — amendment_6 is Town13-only; missing Town03 non-blocking.
5. **Training task register AccessDenied** — ops only.

---

## 9. Changelog of this pack

| Date | Item |
|---|---|
| 2026-10-19 | Gap-close P0–P5; GATE PASS; commit `87ce7f4` |
| 2026-10-19 | This report pack added under `docs/reports/crash_v21_gap_close_20261019/` |

If numbers and this README disagree, **`cv21d_summary.json` wins**; then update `numbers.json` + this file in the same commit.

---

## 10. Next (post-cv21d mix) — agent pointer

Executed 2026-10-19 after GATE PASS. Artifacts under `E:\FA26AI71_Quan\artifacts\crash_eval_20261016\`.

| Phase | Result | Artifact |
|---|---|---|
| P0 claim lock | Vault draft pending user apply; claim scope CARLA-only | `vault_drafts/2026-10-19-cv21d-gap-close.md` |
| P1 FA holdout | **Keep R=30** CARLA candidate; holdout FA **0.234**/10 min (1 onset / 42.65 min) | `p1_fa_holdout_E4R30.json` |
| P2 PED recapture | **All SET_OK** (ped01 0.0, ped02 0.021, ped05 0.0) | `p2_ped_recapture_summary.json`, captures `D:\FA26AI71_crash\cv21e_ped0{1,2,5}_p1` |
| P3 PED lead | Bottleneck = `lead()` requires fused range; **ped_norange** raises crash-warn ped01 2.6%→18%, ped05 0→92%; median GT TTC@warn **0.56 s** → **timing_limit** | `p3_ped_lead_ablation.json` |
| P4 PED pass2 | ped_norange **5/7** avoid; GT-inpath top8 **6/8** avoid; still no full PED gate claim | `p4_ped_pass2_summary.json` |
| P5 A73 | Design only — **no R-grid**; new signal list | `p5_a73_signal_design.md` |

**Report language:** REAR + FA Town13 holdout OK under E4+R30 (CARLA). PED: validity fixed; lead needs no-range person path; many warns still too late for 1.2 s react.

