<#
app_fps_protocol_v1 campaign runner for any machine (handoff 2026-11-12). Runs the steps of a plan JSON (docs/handoff/campaign_remaining.json):
each step = an AdasTest APK built at a git commit + queue variants / rounds. The APK is taken from <DataRoot>/apk/app-adastest-debug_<commit>.apk
or built: git worktree at the commit, model assets copied from <DataRoot>/assets (gitignored in the repo), gradlew assembleAdastestDebug.
Finished runs SKIP (run_app_test_queue.ps1 DONE files), so the same command resumes after a stop / a charge.
  pwsh scripts/phone/campaign.ps1 -Plan docs/handoff/campaign_remaining.json [-Device <ip:port>] [-DryRun]
Env: ADAS_DATA_ROOT (runs, apk, assets; default E:/adastest_data), ADB (adb.exe path, else adb on PATH).
#>
param(
    [Parameter(Mandatory)] [string]$Plan,
    [string]$Device = "192.168.101.13:5555",
    [string]$DataRoot = $(if ($env:ADAS_DATA_ROOT) { $env:ADAS_DATA_ROOT } else { "E:/adastest_data" }),
    [string]$Repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path,
    [datetime]$StopAt = [datetime]::MaxValue,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
if (-not $env:ADB) { $env:ADB = (Get-Command adb -ErrorAction SilentlyContinue).Source }
$q = Join-Path $PSScriptRoot "run_app_test_queue.ps1"
$log = Join-Path $DataRoot "runs/fps_campaign.log"
$steps = (Get-Content $Plan -Raw | ConvertFrom-Json).steps

function Get-Apk([string]$commit) {
    $apk = Join-Path $DataRoot "apk/app-adastest-debug_$commit.apk"
    if (Test-Path $apk) { return $apk }
    if ($DryRun) { return "$apk (to build)" }
    $wt = Join-Path ([IO.Path]::GetTempPath()) "adastest_build_$commit"
    if (-not (Test-Path $wt)) { git -C $Repo worktree add --detach $wt $commit | Out-Null }
    $assets = Join-Path $DataRoot "assets"
    if (-not (Test-Path $assets)) { throw "missing $assets (model assets from the handoff bundle)" }
    Copy-Item -Recurse -Force (Join-Path $assets "*") (Join-Path $wt "apps/android/app/src/")
    Push-Location (Join-Path $wt "apps/android")
    try { & ./gradlew.bat :app:assembleAdastestDebug -q; if ($LASTEXITCODE -ne 0) { throw "build $commit failed" } } finally { Pop-Location }
    New-Item -ItemType Directory -Force (Split-Path $apk) | Out-Null
    Copy-Item (Join-Path $wt "apps/android/app/build/outputs/apk/adastest/debug/app-adastest-debug.apk") $apk
    return $apk
}

$total = 0
foreach ($s in $steps) {
    $apk = Get-Apk $s.commit
    $n = @($s.variants).Count * [int]$s.rounds
    $total += $n
    Write-Output ("STEP {0}: commit {1} apk {2} variants {3} rounds {4} fps_lane '{5}' -> up to {6} runs ({7})" -f
        $s.name, $s.commit, $apk, ($s.variants -join ","), $s.rounds, $s.fps_lane, $n, $s.note)
    if ($DryRun) { continue }
    Write-Output "CAMPAIGN step $($s.name) start $(Get-Date -Format HH:mm:ss) apk $($s.commit)" | Tee-Object -FilePath $log -Append
    & $env:ADB -s $Device install -r $apk *>&1 | Tee-Object -FilePath $log -Append
    $qa = @{ Group = "P"; Device = $Device; Variants = [string[]]$s.variants; Rounds = [int]$s.rounds; Tag = "main"; StopAt = $StopAt; DataRoot = $DataRoot }
    if ($s.fps_lane) { $qa.FpsLane = $s.fps_lane }
    & $q @qa *>&1 | Tee-Object -FilePath $log -Append
}
Write-Output "PLAN: $($steps.Count) steps, up to $total runs (finished runs SKIP)"
