# Literature Search Log

- Search date / `accessed_at`: `2026-09-28`
- Cost policy: free endpoints and official sources only; no paid API keys.
- Scope: lane detection, lane-marking/legal semantics, temporal lane, 3D/ground-plane geometry, relevant metric depth, camera calibration, BDD100K, QCVN, OpenCV, and official repositories cited or required to support named local methods.

## Searches and checks

| Query or operation | Source | Result | Inclusion decision |
|---|---|---|---|
| Local pattern census: `lane|CULane|UFLD|LaneATT|RESA|CLRNet|LSTR|SCNN|LaneNet|BDD100K|QCVN|OpenCV|calibrat|ground-plane|metric depth|temporal|doi|arxiv` over scoped Markdown/notebook Markdown/config/README/report files | Local workspace | Located direct URLs, named methods, and source paths recorded in the master CSV | Included lane-scope matches; excluded unrelated detection/tracking/fly-brain sources |
| DOI lookups for all direct DOI citations | Crossref `api.crossref.org/works/{doi}` | Metadata returned HTTP 200 for the cited DOI set | Canonicalized published papers by DOI |
| arXiv ID lookups: `2004.11757`, `2009.13568`, `2008.13719`, `2203.10350`, `2011.04233`, `1712.06080`, `1811.10203`, `2307.10984`, `1805.04687`, `2406.09414` | arXiv export API | HTTP 200; title/author metadata captured | Retained preprint relations; flagged `2009.13568` as unrelated |
| Title query: "Keep your Eyes on the Lane: Real-time Attention-guided Lane Detection" | arXiv export API | Returned `2010.12035v2` | Corrected LaneATT preprint relation |
| Title queries for BDD100K, SCNN, 3D-LaneNet, LSTR, Depth Anything V2 | Crossref query API | Returned canonical publication DOIs | Added/corrected canonical published rows |
| Official GitHub README checks for UFLD, LaneATT, RESA, CLRNet, LSTR, SCNN, CLRerNet, Depth Anything V2, Metric3D, UniDepth | GitHub REST API / raw GitHub | HTTP 200 | Used only official repository claims and benchmark tables |
| Official arXiv HTML table extraction for RESA and SCNN | `arxiv.org/html/{id}` | HTTP 200 | Verified CULane F1 values without relying on memory |
| LSTR `culane` branch README | raw GitHub official repository | HTTP 200; reports untuned `0.64` CULane F-measure and train+val/500k context | Included with partial-comparability caveat |
| QCVN 41:2024/BGTVT attachment | Government of Vietnam official file host | HTTP 200; `application/pdf`; 25,535,085 bytes | Included as standard/regulation |
| Circular 38/2024/TT-BGTVT official page and PDF | Government of Vietnam official portal/file host | HTTP 200 for page and attachment | Included because directly referenced in the lane-related dataset audit |
| Five OpenCV 4.x pages: calibration, ChArUco, Canny, Hough lines, geometric transforms | Official OpenCV docs | Redirected to `4.13.0`, automated requests returned HTTP 403 | Retained official URLs; no unverified API-shape claim |
| CULane official project page; CVAT official repository | Official project/GitHub pages | HTTP 200 | Verification status updated in master CSV |
| `arXiv:1702.01228` from the master ADAS lane-warning row | Official arXiv export API | HTTP 200; title, four authors, date and abstract verified | Included as downstream lane-departure/TLC context; not treated as a lane-detection baseline |
| `arXiv:2008.10869` from the master ADAS lane-change row | Official arXiv export API | HTTP 200; title, four authors, date and abstract verified | Canonicalized in the master reference table, then excluded as surrounding-vehicle behavior prediction outside the lane geometry/legal/calibration scope |

## Inclusion criteria

- Primary peer-reviewed publication or its official arXiv preprint relationship.
- Official standard/regulation or government document.
- Official project documentation or official repository used by a local config/notebook/report.
- Direct relevance to the scoped lane, legal-semantic, temporal, ground-plane, metric-depth, calibration, BDD100K, or OpenCV evidence chain.

## Exclusions

- `arXiv:2009.13568`: excluded as a LaneATT source because verified metadata is an electrons/phonons paper.
- DOI `10.1109/CVPR42600.2020.00263`: excluded as a BDD100K source because verified metadata is a light-field reconstruction paper.
- Object-detection-only, tracking-only, CARLA-planning, traffic-sign-only, fly-brain, Kaggle, Mapillary, and local-host URLs were outside this lane-reference deliverable unless they directly supported the requested BDD100K/QCVN/lane scope.
- PapersWithCode badges and other secondary leaderboard pages were not used as authority.
- Master-plan sources for object range, vehicle classification, detector/tracker, CARLA and generic lane-change prediction (`arXiv:2008.10869`) were excluded when they did not directly support lane detection, lane legal semantics or physical calibration. The lane-departure/TLC preprint was retained as the only additional lane-warning context source.

## Failures and rate limits

- HTTP `403`: all five checked OpenCV 4.x official pages (camera calibration, ChArUco, Canny, Hough lines, geometric transforms) redirected to 4.13.0 and denied automated fetches. The official URLs remain recorded.
- HTTP `429`: none observed.
- Search-location failure: a Google query did not expose a stable official landing page for Circular 51/QCVN 41; the already-cited government-hosted QCVN PDF was live and retained.
- Local broad extraction initially exceeded answer-size caps; the census was narrowed to URLs/named methods and exact lane-scope sources.

## Current-SOTA limitation

No claim of current global SOTA is made. The evidence matrix uses historically published/repository-reported values from the bounded cited-source set and labels comparability to local evidence explicitly.
