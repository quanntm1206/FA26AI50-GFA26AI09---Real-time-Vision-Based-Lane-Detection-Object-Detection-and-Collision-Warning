# ttc-proof seal + A22 decision pack — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or implement inline). Steps are bite-sized.

**Goal:** Seal hardblock hygiene v10 and publish A22 decision pack without protocol/data invention.

**Architecture:** U1 commit seal → U2 pack builder → U3 narrative → U4 verify.

**Tech stack:** Python 3.11 (win_gpu_venv), existing rie_v2 JSON, markdown under `t3_ttc_proof`.

---

### Task 1: Commit ledger seal (U1)

**Files:** all current modified/untracked under `docs/.../t3_ttc_proof/` hygiene/FINAL/scripts (exclude secrets).

**Steps:**
1. `git status` / `git diff` review
2. Stage t3_ttc_proof hygiene + FINAL + DATA_REQUEST + scripts + closure v10
3. Commit: `docs(ttc-proof): seal hardblock hygiene v10 and FINAL latency`

---

### Task 2: Build A22 decision pack (U2)

**Files:**
- Create: `.../t3_ttc_proof/scripts/build_a22_decision_pack.py`
- Create: `.../results/rie_v2/a22_decision_pack_v1.json`
- Create: `.../A22_DECISION_PACK.md`

**Steps:**
1. Write script reading sandwich/ped14/ped_cf_fail/FINAL/closure
2. Emit JSON with strength caps + fail episode cards
3. Emit markdown one-pager
4. Run script with venv python

---

### Task 3: Narrative sync (U3)

**Files:**
- Modify: `SECTION_4_11_TTC_PROOF_DRAFT.md`, `CLAIMS_MAP.md`, `RIE_LOOP_STATUS.md` (pointer to pack)

**Steps:**
1. Point deploy recommendation to A22 pack
2. State McNemar p=0.25 Moderate; ceiling Strong negative; SoftRain Deferred
3. Commit: `docs(ttc-proof): add A22 decision pack and sync §4.11`

---

### Task 4: Verify (U4)

**Files:** Create `results/rie_v2/a22_pack_verify_v1.json`

**Steps:**
1. Assert pack keys + closure remaining=[]
2. Write verify stamp

---

## Done when

- Two commits (or one combined if cleaner) on `exp/ttc-proof`
- Pack + verify JSON exist
- No SoftRain Established claim
