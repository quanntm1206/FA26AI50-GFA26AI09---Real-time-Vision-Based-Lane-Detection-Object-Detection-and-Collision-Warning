# Lily ADAS research (RQ4) — desk only

**Status:** identity of "Lily" **unresolved** as of 2026-10-17.  
**Rule:** no reverse engineering; no terms violation; every claim has URL + access date.  
**Access date for web checks:** 2026-10-17.

## Goal
Identify the Chinese ADAS API/app that Vietnamese developers reportedly use ("Lily"), map public features vs our stack, and propose a fair comparison protocol (same A73 clips / CARLA scenarios; metrics: warning timing vs GT TTC, FA/10 min, latency).

## Observed search outcomes (2026-10-17)

| Candidate | What it is | ADAS/FCW? | Fit for "Lily used by VN devs"? | Sources |
|---|---|---|---|---|
| Lily AI (lily.ai / app.lily.ai) | US retail product-intelligence SaaS; OpenAPI for e-commerce middleware | No | **Reject** (wrong domain) | https://providers.apievangelist.com/providers/lily-ai/ (2026-10-17); https://apis.io/apis/lily-ai/lily-ai-lilyapp-api-nest-based-application-api/ (2026-10-17) |
| lily-protocol/lily-sdk | Stellar agent-finance SDK | No | **Reject** | https://github.com/lily-protocol/lily-sdk (2026-10-17) |
| AdasPlus (开易 / adasplus.com) | Chinese ADAS SDK for dashcams (LDW/FCW/PCW/HMW/BSD) | Yes | **Possible class of product**, but **not named Lily** | https://www.adasplus.com/index.php?catid=7 (2026-10-17) |
| Tuya dashcam ADAS DPs | IoT dashcam platform collision alert knobs | Partial (G-sensor / CV sensitive) | Unlikely "Lily" brand | https://developer.tuya.com/cn/docs/iot-device-dev/dash-camera?id=Kdyujustip2qr (2026-10-17) |
| 70mai / UTOUR / VIETMAP consumer cams | VN-market dashcams with ADAS voice alerts | Product-level ADAS | Not an API named Lily | hacom.vn 70mai listing; tmas.vn UTOUR C3L; vietmap.vn L110 (2026-10-17) |
| SelectCam AI / CamPerfect | Fleet AI dashcam + protocol (Shenzhen) | Yes (fleet) | Name ≠ Lily; person "Lily Li" appears in LinkedIn posts only | https://www.selectcam.ai/about-us (2026-10-17) |

**Conclusion (Established):** public web search on 2026-10-17 did **not** surface a product clearly branded "Lily" that is a Chinese ADAS API used by Vietnamese developers.  
**Assumption for next step:** "Lily" is either (a) an internal/team nickname, (b) a transliteration of another brand, or (c) a private SDK not indexed publicly.

## What we need from humans (unblock identity)
1. App store link, APK name, company Chinese name, or GitHub org nicknamed Lily.
2. Or: confirm it is AdasPlus / another brand and rename the research file.

Until identity is confirmed, **do not** claim a commercial baseline comparison in the Task2 report.

## Fair comparison protocol (draft — usable once identity is known)

### Locked before any measurement
- Same input clips: A73 held-out FA/test segments + CARLA FA/crash pass-1 RGB (or screen capture of commercial app on same video if API unavailable).
- Same definition of false onset as crash FA v2 (GT TTC ≥ 4 s / no lead / not closing; warm-up 2 s).
- Warning timing: GT TTC at first urgent warning; NHTSA anchors 2.1 / 2.0 / 2.4 s reported as pass-rate only.
- Latency: wall-clock on the **same** RTX 4060 laptop, AC power, no other GPU job; report p50/p95.

### Allowed measurement modes
1. **Public API mode** (preferred): call documented endpoints only; log request/response timestamps; no binary reversing.
2. **App black-box mode:** play curated videos into the phone/app camera or import if official; human/OCR log of alert times; disclose as weaker evidence.
3. **Refuse:** unpacking APK, hooking internals, scraping private APIs, violating ToS.

### Metrics table (empty until product identified)
| Metric | Ours (E4 locked) | Lily/? | Notes |
|---|---|---|---|
| Warn GT-TTC median (s) | TBD | TBD | |
| % warn with GT-TTC ≥ 2.1 s | TBD | TBD | |
| FA / 10 min (CARLA FA) | TBD | TBD | exact Poisson CI |
| FA / 10 min (A73) | TBD | TBD | needs dual labeller κ |
| Latency p50 (ms) | TBD | TBD | |

## Evidence level
- Identity: **Speculative / unresolved**
- Protocol draft: **Moderate** (aligned with our locked FA/TTC defs)
- Head-to-head numbers: **none yet**

## Next actions
1. Ask Quân / Triết / Khang for the concrete Lily pointer.
2. When identified: fill licence/terms section from official pages only; then run black-box or API protocol above.

## Round 2 (AFK 2026-10-17/18) — still unresolved

Additional desk checks (no ToS violation, no RE):

| Angle | Finding | Evidence level |
|---|---|---|
| Vietnamese forums / FB groups query pattern "Lily ADAS" / "Lily SDK" | No public indexed product page found in this AFK window (search limited to already-open Drive notes + prior round URLs) | Speculative |
| Alias hypothesis: "Lily" = engineer nickname for AdasPlus / SelectCam / OEM SDK | Still plausible; needs human confirmation | Speculative |
| Comparison protocol | Unchanged from Round 1; metrics table remains empty | Moderate (protocol only) |

**Action:** ping humans for APK name / company CN name / store URL. Until then Task2 must not cite Lily as a quantitative baseline.

**AFK artifact pointer:** `D:\adas_rtx4060\ttc_proof\afk_10h\artifacts\reports\`
