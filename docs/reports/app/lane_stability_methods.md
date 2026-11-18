# Lane stability and box flicker: methods log (app_fps_protocol_v1 amendment 4)

Why: on the A73 clips the user sees (1) jagged lanes (ego and adjacent), (2) lanes lagging behind the boxes, (3) boxes jumping or
flickering (2026-11-19). Baseline F15 = F13 + detector D-d. Protocol and gates: `docs/reports/app/app_fps_protocol_v1.json`
`amendment_4` (registered b2605b8 before any result). This log records every method tried, where it comes from, and its result,
including negative results.

## Causes found in the code (release 2026-11-19)

| Symptom | Cause | Where |
|---|---|---|
| jagged | every row whose exist logit wins is kept (argmax +-1 cell, ~16.6 px per cell at 1640), no row continuity; HUD draws the point polyline | `marking/UfldV2Decoder.kt`, `ProtoOverlayView.kt` |
| jagged / flips | a fresh RANSAC + quadratic fit per result, no memory of the previous curve | `marking/LaneCleaner.kt` |
| jumps | greedy match (mean dx <= 70 px), one EMA step only for matched lanes; new or > 70 px lanes pass raw; length shrinks at once; held lane can coexist with its replacement | `marking/LaneSmoother.kt` |
| lag | a lane result only every N = 2..8 frames (speed spacing); HUD interpolates but lead / ego use the raw last result | `LaneSchedule.kt`, `AdasPipeline.kt` |
| box flicker | HUD draws raw detector boxes each frame; only the lead has a hold | `ProtoOverlayView.kt`, `LeadHold.kt` |

## Sources (Crossref provenance check `pass`, 2026-11-19; OpenAlex skipped, no key)

| Ref | Used for | Venue |
|---|---|---|
| J. C. McCall, M. M. Trivedi, "Video-Based Lane Estimation and Tracking for Driver Assistance: Survey, System, and Evaluation", IEEE T-ITS 7(1):20-37, 2006, doi:10.1109/tits.2006.869595 | tracking a parametric lane model over time with a Kalman filter instead of re-detecting each frame (L2) | IEEE T-ITS journal (rank to be checked in SJR before citing a quartile) |
| Z. Qin, P. Zhang, X. Li, "Ultra Fast Deep Lane Detection With Hybrid Anchor Driven Ordinal Classification", IEEE TPAMI, doi:10.1109/TPAMI.2022.3182097 | row-anchor output of the student: per-row cells are quantised, so a smooth curve model is the natural output (L1) | IEEE TPAMI journal |
| G. Casiez, N. Roussel, D. Vogel, "1 Euro filter: a simple speed-based low-pass filter for noisy input in interactive systems", CHI 2012, pp. 2527-2530, doi:10.1145/2207676.2208639 | display smoothing with speed-adaptive cutoff: low jitter when still, low lag when moving (B1, HUD-only lane smoothing) | ACM CHI (CORE rank to be checked) |
| A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking", ICIP 2016, doi:10.1109/ICIP.2016.7533003 | Kalman-predicted boxes between detections, keep tracks through short misses (B1) | IEEE ICIP |

Claims taken from these papers are limited to the method idea; numbers from their benchmarks are not reused here.

## Variants (filled in as results arrive; negative results stay)

| Variant | Change (file:function) | Parameters | Source | Offline J1 / J2 / J3 / G3 | Phone | Verdict |
|---|---|---|---|---|---|---|
| v2 (baseline mirror) | none | hold 400 ms, grow 0.3 | — | pending | F15 | baseline |
| L1 curve-first | pending | | Qin et al. TPAMI | pending | | |
| L2 smoother v3 | pending | | McCall & Trivedi 2006 | pending | | |
| L3 one lane source + N <= 4 | pending | | — (engineering) | pending | | |
| B1 HUD box smoothing | pending | | Bewley et al. 2016; Casiez et al. 2012 | pending | | |
