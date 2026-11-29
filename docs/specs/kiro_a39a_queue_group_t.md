# Kiro spec — amendment 37 tier 2: queue Group T (default stack over arbitrary A73 drive segments)

File: `scripts/phone/run_app_test_queue.ps1` only. Do not touch anything else, do not run the phone, do not commit.
Reuse the existing helpers (`Push-Clip`, `Run-One`, `Wait-Battery`, `Wait-Unpowered`, `Wait-Cool`, `Merge-Es`, pull logic) —
read how Group P builds its F16 run and copy that pattern; no duplicated launch code.

1. Add "T" to the `-Group` ValidateSet. New params (only used by T):
   - `[string[]]$Segments = @()` — local mp4 paths (e.g. `E:/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_20261004_082052.mp4`).
   - `[string]$TExtrasJson = ""` — path to a JSON object of run extras (the default stack, e.g. the "A" object of
     `E:/week_runs/g8_extras.json`); merged on top of the F16 base exactly like Group P merges F16 extras.
2. For each segment `LaneTeach_<id>.mp4`:
   - GPS: build `<tmp>/gps_<id>.csv` with header `video_ms,speed_mps,speed_acc_mps` from
     `<drive>/raw/Documents/LaneTeach/<id>/gps.csv` (same column names exist there; keep rows in order), push it next to the clip
     the same way Group P pushes `gps_clip20.csv`, and override the extra `gps_csv = clips/gps_<id>.csv` for this run.
   - Duration: `duration_s` = floor(ffprobe duration of the mp4) (use `ffprobe -v error -show_entries format=duration -of csv=p=0`).
   - Label `T_<id>`; cool-down + battery rules exactly as Group P (on battery, `Wait-Cool`).
   - After the run is pulled successfully, delete the clip and the gps csv from the phone (`/data/local/tmp` and the app's
     `files/clips` copy) to keep phone storage free. Never delete the local files.
3. `-DurationP` ValidateSet must not restrict Group T (T uses the per-segment duration).
4. Parse check only: `pwsh -NoProfile -Command "$null = [System.Management.Automation.Language.Parser]::ParseFile('scripts/phone/run_app_test_queue.ps1', [ref]$null, [ref]$e); $e.Count"` prints 0.
5. If `tests/phone/test_app_test_scripts.py` checks this script's text/params, run it:
   `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_app_test_scripts.py -q` (from /mnt/e/wt_app_test) and keep it green.

Reply with the diff summary (line numbers) and the parse / pytest output.
