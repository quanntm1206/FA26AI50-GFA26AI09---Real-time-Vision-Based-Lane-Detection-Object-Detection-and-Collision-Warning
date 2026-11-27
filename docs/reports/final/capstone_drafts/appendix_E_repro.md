# Appendix E. Reproduction notes

**Data and code availability.** Table E.1 says what the report releases and what it withholds. The numbers of Section 4.5 can be regenerated from the released score files with `python scripts/ext75/ch4c_tables.py`; no video is needed.

Table E.1. What is released with the report, and what is withheld?

| Item | Status | Reason |
|---|---|---|
| Owner and second-labeller labels, onset tables, score files (`docs/reports/final_RP_data`) | released | contain no images or coordinates |
| Evaluation code (`scripts/ext75`, the check scripts, the build scripts of this report) | released | none |
| Hashes of the model weights (Section 3.5 and this appendix) | released | identify the exact models |
| Model weights | on request | size and licence of third-party parts |
| Raw A73 videos and frames | withheld | faces, plates and routes of other road users |
| GPS and IMU logs | withheld | coordinates of the drive |
| Third-party clones used for the comparison | not copied | public repositories; commits are given below |
| Distance and TTC module results (GitHub branches `ttc/dev-oxs-v13-20261121` and `depth/dev-math-model-20261121`, commit 856e08c8, author Khang) | public repository, not copied | cited by branch and commit; the branch is not merged into `final_RP` |

Table E.2. Which seeds are recorded in the sources?

| Item | Seed | Where |
|---|---|---|
| Lane student training, three seeds compared | 17 chosen; the other two are not stated | Section 3.3 |
| CULane baselines | 17, 29, 43 | Table 4.2.1 |
| Detector D-d | 17 (single seed) | Section 3.5 |
| Range and TTC pipeline studies, bootstrap | 17 (2,000 resamples) | Section 4.2 |
| Comparison bootstrap and page shuffle | 74, 75 (10,000 resamples) | Sections 3.4 and 4.5 |
| Calibration images of the HTP export | 17 (300 CULane images) | Section 5.1 |
| Other training runs (D2 student, brake-light classifier, lane fine-tune) | stated for some runs in the appendix tables, not for the others | Appendix C |

**Code and data.** All code is on branch `final_RP` of the project repository. Numbers of Chapter 4.5 are generated from `docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json` and `a76_scores/score_a76b.json` by `scripts/ext75/ch4c_tables.py`; headline numbers are checked by `scripts/check_numbers.py` against `canonical_numbers.json`. The copies of result files carry their sha256 in `docs/reports/final_RP_data/MANIFEST.json` (Appendix B).

**Protocol.** Every experiment is a key of `docs/reports/app/app_fps_protocol_v1.json` (Appendix A). A rule and a gate are registered before the first number of the experiment; later additions are registered as lettered addenda (for example 75h, which was registered after its numbers had been seen, and says so).

**Statistics.** Paired bootstrap over the 11 test segments with 10,000 resamples and seed 74 or 75 by comparison (2,000 resamples and seed 17 in the pipeline studies of Section 4.2); exact Poisson intervals for rates per hour; Wilson intervals for proportions.

**Versions of the compared systems.** openpilot v0.11.2 (commit 6939d172e85e3b91f16d90cc8de72e8f938cc196), flowpilot (commit 59f5cf3ff0fb5ca7b483b146f3bf4fee30239410), open-adas (commit 4b739267d5da402730fcec697b4c8646f39f8ac1), Lyne-ADAS (commit 09da6dc762e6364ada2c5d7a1a3458cee5bd9ad0), Vehicle-CV-ADAS (d292461aba91b4b3a8fef9231c76f45ede82165a), self-driving-ish (b9f72be7143a20212d33550bd23b54364019820b). The OURS phone runs log the detector model hash d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f and the lane model hash 71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301; no app commit is recorded.

**Hardware.** Phone: Samsung Galaxy A73 (Snapdragon 778G). PC: one RTX 5060 Ti under WSL for the replays and the latency benchmark; an RTX 4060 and a laptop CPU were used for some timings of Section 4.2.

**Checks run before submission.** `python scripts/check_budget.py` (words, tables, figures per chapter), `python scripts/check_numbers.py` (headline numbers), `python docs/reports/final/capstone_drafts/check_sources.py` (source tags), `python -m pytest tests/ext75 -q` (27 passed, 1 skipped at the time of writing).

**Supplementary media.** Figure 1.2 uses three frames from the side-by-side clips in the project Drive folder `ADAS/final_RP_media/a75_sbs` (`phone_vs_phone_20261004_082052_0055.mp4` at 8.4 s, `phone_vs_phone_20261004_082052_0402.mp4` at 8.4 s, `ourspc_vs_oursphone_20261004_132657_0000.mp4`, right panel, at 14.1 s). Faces and licence plates were blurred with Meta EgoBlur Gen2 (Apache-2.0) by `scripts/egoblur_frames.py`; the raw frames were not kept. Figure 5.4 uses six frames of the screen recording `ADAS/final_RP_media/demo_v2/rec2_v2sound_Screen_Recording_20261126_123219.mp4` (video times 60.0, 48.0, 90.0, 104.5, 120.0 and 115.0 s; the replay starts about 30 s into the recording), cropped to the video area and blurred with EgoBlur Gen2. No video is embedded in the report.

**Not reproducible from the repository.** The raw A73 videos, the raw runs under the owner's drives and the third-party clones are not in git; their results are the copied files listed in Appendix B.
