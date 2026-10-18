# PROTOCOL_NOTE_EP006_MECHANISM

**Episode:** `ep006_PED_ClearNoon_30kmh_0011` (not SoftRain `ep006_CCRs_*`)  
**Deploy lock:** A22 @ reaction_s=1.2 / brake=1.0  
**Corpus:** regen RGB reinfer overlay on sealed runtime GT (Moderate fidelity)  
**Artifact:** `results/rie_v2/ep006_a22_suppress_trace_v1.json`

## Question
Why does A22 emit no warning on ep006 under reinfer overlay while a hypothetical warn at t=2.0s would avoid collision under reaction=1.2?

## Observed
- Reinfer ped dets present early (`n_ped_dets=227` across 82 frames).
- A22 **does** inject size-prior (`episode_has_person_risk=False` after CF-merge strip → inject True).
- A23 always-inject: same result as A22 (`t_warn=null`, CF `no_warning`) — inject gate is **not** the differentiator.
- Cross-phase size-prior TTC counts (A22): `n_ok_k=0`, `n_ttc_ge_thr_use=16`, `n_ttc_lt_min_ttc=7`.
- Diagnostic thr_size sweep: warn appears only for thr_size≥8 at t≈6.4–7.0s; **CF still fails** at reaction=1.2.

## Established (Moderate; single-episode mechanism)
**H3 geometry/timing band residual:** size-prior TTC never sustains the A22 in-band window `[min_ttc=2.2, thr_size=5.0)` early enough for a CF-saving warn. Raising thr_size is **not** a single deployable knob (late warn, CF still fail).

| Hypothesis | Verdict |
|---|---|
| H1 thr_size alone | Rejected as A24 candidate (late warn only; CF fail) |
| H2 inject / late-only sparsity | Rejected (A22 already injects; A23 identical) |
| H3 TTC band / timing | **Supported** |
| H4 track/class missing | Rejected (size-prior rows used on cross) |

## Decision (P2b)
- **No A24.** Seal ep006 as **Established residual miss** under A22@1.2 + reinfer overlay.
- Keep deploy **A22 @ 1.2**.
- Keep **A22_reinfer** as Moderate optional enrichment (ep014/015 help; ep006 residual).
- **Stop further offline rule search** on ped14 for this residual family.
- Reaction≤1.0 remains protocol-gated (out of scope).

## Strength
Moderate (regen single-episode mechanism + prior sandwich). Do not upgrade to Strong without bit-identical RGB or new held-out ped episodes.
