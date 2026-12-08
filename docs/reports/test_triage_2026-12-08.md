# Test triage, 2026-12-08 (branch `tooling/repo-hygiene-defence`)

Clean Python 3.11.9 venv, `pip install -e ".[dev]"`, `python -m pytest -q` on Windows 11.

| Run | Result |
|---|---|
| Before (origin/main, venv with core deps only) | 49 failed, 2174 passed, 33 skipped, 13 errors |
| After | 1 failed, 2230 passed, 35 skipped, 33 deselected (`needs_data`), 6 files not collected (listed by the run) |

## What changed each failure

| Cause | Tests | Fix |
|---|---|---|
| Package not declared (matplotlib, scikit-learn, Flask, onnx, reportlab) | not counted separately | Added to the `dev` extra with pinned versions |
| torch not installed (CUDA build comes from `envs/*.yml`) | 3 files + 3 tests | `needs_torch`: skipped only when torch is missing |
| Data outside git: `artifacts/`, `external/lane/*` clones, `E:\FA26AI71_Quan\…`, `.artifacts/handoffs` | 3 files + 33 deselected tests | `needs_data` (deselected by default; skipped only when the named path is missing) |
| `test_quan_lane_demo_web` (15) | 15 | Host disk only: the app refuses jobs with < 2 GB free in TEMP; C: had 1.1 GB. All pass with TEMP on D:. Not changed |
| `test_looming::…under_ten_milliseconds` | 1 | Timing test, fails under load, passes alone. Not changed |
| `phone_parity.py --help` crashes on a cp1252 console (`↔`) | 1 | Real bug: stdout reconfigured to UTF-8 in `main` |
| Notebook 06 fallback `DisplayImage = lambda filename: …` called with `width=` | 1 | Real bug: lambda accepts `**_kwargs` |
| `test_lane_handoff_evidence::…are_current`: manifest hashes 4 files outside git; 3 tracked CSVs differ only by CRLF checkout | 1 | `needs_data`. CRLF note: hashes match with LF line ends |

## Still failing (left red on purpose)

| Test | Error | Note |
|---|---|---|
| `tests/depth/test_run_fly_looming_v2.py::test_dry_run_reports_unicode_paths_without_creating_run_artifacts` | `run_dir=…\th? nghi?m\…`: the pwsh child prints the Vietnamese path in the console code page, so `ử`/`ệ` become `?` | Windows-only encoding bug in the launcher output; expected to pass on the Linux CI runner |
