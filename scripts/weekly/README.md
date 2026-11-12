# Week autopilot (13–20/11/2026, user away)

Runs the GPU/CPU jobs of the week plan one tick at a time. Code here (branch `tooling/feat-week-autopilot`); queue and state outside git:

```
E:/week_runs/
  queue/<area>.json   jobs written by each area session (object.json, lane.json, depth.json, app.json, ...)
  state/<id>.json     status per job (pending / running / done_pass / done_fail / failed), <id>.exit = exit code
  logs/<id>.log       job output (also visible in the job's own console window)
  results/<id>.json   gate output
  status.md / .json   table after every tick
  STOP                create this file to stop starting new jobs
```

Tick: `python scripts/weekly/autopilot.py tick --root E:/week_runs --queue E:/week_runs/queue` (add `--dry-run` to see what would
start). A scheduled task runs it every 3 h. At most one GPU job and one CPU job run at a time; a job starts only when its
`depends_on` jobs passed their gate (`after`: finished in any way), the disk has `needs.disk_gb` free and no foreign process is
on the GPU. A failed job is never retried automatically: read its log, fix, then delete `state/<id>.json` to requeue.

Job fields:

| field | meaning |
|---|---|
| `id` | unique, e.g. `O2_s17` |
| `area`, `title`, `report_to` | `object` / `lane` / ...; session to message (`Object`, `Lane`, `self`) |
| `cwd`, `cmd` | working directory and PowerShell command (runs in a child pwsh; non-zero exit = failed) |
| `needs` | `{"gpu": true, "disk_gb": 15, "disk_path": "D:/"}` |
| `depends_on`, `after` | job ids |
| `prio` | lower starts first (GPU order of the plan: O1 10, L1_s17 20, O2_s17 30, seeds 40+, O3 60) |
| `done_marker` | file that must exist when the job succeeded (e.g. the result json) |
| `gate_cmd` | PowerShell command printing one JSON object with `pass` (+ `metric`, `value`, `threshold`) |
| `max_hours` | reported as stale after this long (not killed) |

Rules (plan `abundant-giggling-puffin.md`): gates registered before a run; no CULane / BDD test or sealed sets; one variable per
experiment; seed 17 first, seeds 29 / 43 only after a PASS; every training run in its own visible window.
