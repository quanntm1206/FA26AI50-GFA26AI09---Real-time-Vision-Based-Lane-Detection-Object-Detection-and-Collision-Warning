# Kiro spec — amendment 35: F16 extras accept det_variant

File: `scripts/phone/run_app_test_queue.ps1` only. Do not touch anything else, do not run the phone, do not commit.

1. In `$F16Keys` (line ~51) append `"det_variant"` at the end of the array.
2. In `$F16Values` add `det_variant = @("544x960_fp16_dd", "448x800_fp16_dd")` (put it after the existing `tracker = @(...)` entry,
   same hashtable, same style). Add a trailing comment `# amendment 35: detector input size`.
3. Check how F16 extras are merged into the run extras (comment near line 116: "the variant's keys on top (a variant may replace a
   base key, e.g. F15 / F16 det_variant)"): an F16 extra `det_variant` must REPLACE the base / F15 `det_variant`, not be dropped or
   duplicated. If the current merge already does this, change nothing there; otherwise make the F16 extra win. Explain which.
4. Verify by parsing only: `pwsh -NoProfile -Command "$null = [System.Management.Automation.Language.Parser]::ParseFile('scripts/phone/run_app_test_queue.ps1', [ref]$null, [ref]$e); $e.Count"` must print 0.

Reply with the diff summary and the answer to point 3 (with line numbers).
