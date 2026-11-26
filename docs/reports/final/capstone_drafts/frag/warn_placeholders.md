# warn placeholders (ch4b_warning.md; the appendix has none)

| placeholder | what | producing script | expected file |
|---|---|---|---|
| `{{A73_OURS_FALSE_PER_H_PESS}}` | OURS on the phone, A73 6 segments: false level >= 1 per hour, unlabelled onsets counted invalid (pessimistic) | E:/wt_app_test/scripts/phone/compare_score.py (amendment 74); labels from E:/wt_app_test/scripts/ext75/label_blind.py + label_supplement.py | E:/week_runs/a74/compare_score.json |
| `{{A73_OURS_FALSE_PER_H_OPT}}` | same, unlabelled onsets counted neutral (optimistic) | compare_score.py | E:/week_runs/a74/compare_score.json |
| `{{A73_OURS_FALSE_PER_H_EST}}` | same, ratio estimate of amendment 75b for unlabelled clusters | E:/wt_app_test/scripts/ext75/score_all.py | E:/week_runs/a75/score.json |
| `{{A73_OURS_NUISANCE_PER_H}}` | OURS, nuisance flag (amendment 75d) per hour | score_all.py | E:/week_runs/a75/score.json |
| `{{A73_OURS_PPV_STRICT}}` | OURS, strict PPV = valid threat / all labelled onsets (amendment 75d) | score_all.py | E:/week_runs/a75/score.json |
| `{{A73_NAIVE_FALSE_PER_H_PESS}}` | NAIVE arm of amendment 74, pessimistic false per hour (NAIVE is not in the brief's SYSTEM list; added for amendment 74) | compare_score.py | E:/week_runs/a74/compare_score.json |
| `{{A73_NAIVE_FALSE_PER_H_OPT}}` | NAIVE, optimistic | compare_score.py | E:/week_runs/a74/compare_score.json |
| `{{A73_NAIVE_FALSE_PER_H_EST}}` | NAIVE, ratio estimate | score_all.py | E:/week_runs/a75/score.json |
| `{{A73_NAIVE_NUISANCE_PER_H}}` | NAIVE, nuisance per hour | score_all.py | E:/week_runs/a75/score.json |
| `{{A73_NAIVE_PPV_STRICT}}` | NAIVE, strict PPV | score_all.py | E:/week_runs/a75/score.json |
| `{{A73_OURS_FALSE_PER_H_DIFF_CI}}` | paired segment bootstrap 95 % interval of OURS minus NAIVE for the false-per-hour rate (10,000 resamples, seed 74); claimed only if it excludes 0 under both countings | compare_score.py | E:/week_runs/a74/compare_score.json |
