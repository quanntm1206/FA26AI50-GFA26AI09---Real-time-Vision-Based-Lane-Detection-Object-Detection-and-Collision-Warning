<#
Kiro task driver (phone_vs_teacher_v1, 2026-11-14): runs Kiro CLI on a task list without Claude.
For each task in <TasksJson> (in order, skipping done/blocked, waiting for "after" tasks and "needs" paths):
  Kiro writes code from the task spec (fs tools only, no shell) -> the driver runs accept_cmd -> on failure the last 80 output lines
  go back to Kiro, up to MaxTries -> on success git add of the task's "files" only, commit, push the current branch (no force).
State: <StateDir>/state.json, logs <StateDir>/logs/<id>_<try>.log, summary <StateDir>/status.md. Never deletes files.
Stops (no task started) when <StopFile> exists or a free-space check fails (< 2 GB on D: or E:).
  pwsh -NoProfile -File scripts/kiro/kiro_driver.ps1 -TasksJson E:/week_runs/kiro/kiro_tasks.json -RepoDefault E:/wt_eval   (a task may set "repo")
#>
param(
    [Parameter(Mandatory)] [string]$TasksJson,
    [Parameter(Mandatory)] [string]$RepoDefault,
    [string]$StateDir = "E:/week_runs/kiro",
    [string]$StopFile = "E:/week_runs/STOP",
    [int]$MaxTries = 3,
    [int]$MaxTasksPerRun = 3,
    [string]$Model = "claude-sonnet-5.5",
    [string]$Effort = "high"
)
$ErrorActionPreference = "Stop"
$env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
New-Item -ItemType Directory -Force (Join-Path $StateDir "logs") | Out-Null
$lock = Join-Path $StateDir "driver.lock"
if (Test-Path $lock) {
    $age = (Get-Date) - (Get-Item $lock).LastWriteTime
    if ($age.TotalHours -lt 6) { Write-Host "another driver run is active (lock $([int]$age.TotalMinutes) min)"; exit 0 }
}
Set-Content $lock (Get-Date -Format o)
try {
    if (Test-Path $StopFile) { Write-Host "STOP file present"; exit 0 }
    foreach ($d in "D", "E") {
        $free = (Get-PSDrive $d).Free / 1GB
        if ($free -lt 2) { Set-Content $StopFile "kiro_driver: drive ${d}: ${free} GB free < 2 GB at $(Get-Date -Format o)"; exit 0 }
    }
    $tasks = (Get-Content $TasksJson -Raw | ConvertFrom-Json).tasks
    $statePath = Join-Path $StateDir "state.json"
    $state = @{}
    if (Test-Path $statePath) { (Get-Content $statePath -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $state[$_.Name] = $_.Value } }
    function Save-State {
        $state | ConvertTo-Json -Depth 5 | Set-Content $statePath
        $lines = @("# Kiro driver status ($(Get-Date -Format s))", "", "| id | status | tries | note |", "|---|---|---|---|")
        foreach ($t in $tasks) {
            $s = $state[$t.id]
            $lines += "| $($t.id) | $(if ($s) { $s.status } else { 'pending' }) | $(if ($s) { $s.tries } else { 0 }) | $(if ($s) { $s.note } else { '' }) |"
        }
        Set-Content (Join-Path $StateDir "status.md") ($lines -join "`n")
    }
    $done = 0
    foreach ($t in $tasks) {
        if ($done -ge $MaxTasksPerRun) { break }
        $s = $state[$t.id]
        if ($s -and $s.status -in @("done", "blocked")) { continue }
        $waiting = @($t.after | Where-Object { $_ -and (-not $state[$_] -or $state[$_].status -ne "done") })
        if ($waiting.Count) { continue }
        $missing = @($t.needs | Where-Object { $_ -and -not (Test-Path $_) })
        if ($missing.Count) { $state[$t.id] = @{ status = "waiting"; tries = 0; note = "needs $($missing -join ', ')" }; continue }
        $Repo = if ($t.repo) { $t.repo } else { $RepoDefault }
        $tries = if ($s) { [int]$s.tries } else { 0 }
        $feedback = ""
        $ok = $false
        while ($tries -lt $MaxTries -and -not $ok) {
            $tries++
            $log = Join-Path $StateDir "logs/$($t.id)_$tries.log"
            $prompt = "Read the spec at $($t.spec) and implement it in this repo. Only create or edit these files: $($t.files -join ', '). " +
                "Do not run commands, do not commit, do not delete files, do not read dataset images." + $feedback
            Push-Location $Repo
            try {
                & kiro-cli chat --no-interactive --trust-workspace --trust-tools=fs_read,fs_write,grep,glob --model $Model --effort $Effort $prompt *> "$log.kiro"
                # review 2026-11-14: never run accept_cmd when Kiro touched a file outside the task's list (nothing is reverted or deleted)
                $allowed = @($t.files | ForEach-Object { $_ -replace '\\', '/' })
                $changed = @(git -C $Repo status --porcelain --untracked-files=all | ForEach-Object { ($_.Substring(3) -replace '"', '') -replace '\\', '/' })
                $outside = @($changed | Where-Object { $c = $_; $c -notin $allowed -and -not ($allowed | Where-Object { $_.EndsWith("/") -and $c.StartsWith($_) }) })
                if ($outside.Count) {
                    $out = "files changed outside the task list: $($outside -join ', ')"
                    $code = 9
                    $tries = $MaxTries
                } else {
                    $out = & pwsh -NoProfile -Command $t.accept_cmd 2>&1 | Out-String
                    $code = $LASTEXITCODE
                }
            } finally { Pop-Location }
            Set-Content $log $out
            if ($code -eq 0) { $ok = $true; break }
            $tail = ($out -split "`n" | Select-Object -Last 80) -join "`n"
            $feedback = " The acceptance command '$($t.accept_cmd)' failed (exit $code). Fix the code. Last output lines:`n$tail"
        }
        if ($ok) {
            foreach ($f in $t.files) { if (Test-Path (Join-Path $Repo $f)) { git -C $Repo add -- $f } }
            git -C $Repo diff --cached --quiet
            if ($LASTEXITCODE -ne 0) {
                git -C $Repo commit -q -m "$($t.id): $($t.title) (Kiro, accept: $($t.accept_cmd))"
                git -C $Repo push -q origin HEAD 2>&1 | Out-Null
            }
            $state[$t.id] = @{ status = "done"; tries = $tries; note = (git -C $Repo rev-parse --short HEAD) }
        } else {
            $state[$t.id] = @{ status = "blocked"; tries = $tries; note = "accept failed $MaxTries times, see logs/$($t.id)_$tries.log" }
        }
        $done++
        Save-State
    }
    Save-State
} finally { Remove-Item $lock -ErrorAction SilentlyContinue }
