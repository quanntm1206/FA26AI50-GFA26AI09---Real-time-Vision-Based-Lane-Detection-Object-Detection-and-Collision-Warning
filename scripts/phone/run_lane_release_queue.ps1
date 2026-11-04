# phone_lane_release_protocol_v1: step A7 (4 x 600 s) then 3 rounds x 4 configs x 1200 s, battery powered (adb over Wi-Fi).
#   pwsh -File scripts/phone/run_lane_release_queue.ps1 [-SkipA7] [-Rounds 1,2,3]
# Before each run: battery >= 20 % (amendment 1; was 60 %) and not USB powered, otherwise it logs WAIT_CHARGE / WAIT_UNPLUG and polls every 60 s.
# STOP flag file stops before the next run. Log: D:\FA26AI71_lane_phone\release_queue.log
param(
    [switch]$SkipA7,
    [int[]]$Rounds = @(1, 2, 3),
    [string]$Root = "D:\FA26AI71_lane_phone",
    [string]$Clip = "D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4",   # 10-min clip concatenated twice (ffmpeg -c copy); old APKs cannot loop
)
$ErrorActionPreference = "Stop"
$pb = Join-Path $PSScriptRoot "push_bench.ps1"
$py = Join-Path $Root "venv\Scripts\python.exe"
$log = Join-Path $Root "release_queue.log"
$out = "$Root/runs_rel"
$apk = @{ baseline = "$Root\apks\baseline_63a9a60.apk"; A = "$Root\apks\A_d932a6a.apk"; Aplus = "$Root\apks\Aplus.apk"; Aplus_v7 = "$Root\apks\Aplus.apk" }
$adb = "adb"

function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Tee-Object -FilePath $log -Append }
function Stopped { if (Test-Path "$Root\STOP") { Log "STOPPED by flag"; return $true }; return $false }
function Battery {
    $bs = @(& $adb shell "dumpsys battery" 2>$null)
    $g = { param($k) (($bs | Select-String -Pattern "^\s+$k" | Select-Object -First 1).Line -split ":")[-1].Trim() }
    return @{ level = [int](& $g "level"); usb = (& $g "USB powered") -eq "true"; ac = (& $g "AC powered") -eq "true" }
}
function Wait-Battery {
    $needCharge = $false
    while ($true) {
        $b = Battery
        if ($b.level -lt 20) { $needCharge = $true }
        if ($needCharge -and $b.level -lt 85) { Log "WAIT_CHARGE level=$($b.level) (plug in until >= 85 %)"; Start-Sleep 60; continue }
        if ($b.usb -or $b.ac) { Log "WAIT_UNPLUG level=$($b.level) (unplug USB; adb stays on Wi-Fi)"; Start-Sleep 60; continue }
        Log "battery ok level=$($b.level)"; return
    }
}
function Run-Stream($cfg, $tag, $seconds, $extra) {
    if (Stopped) { exit }
    # resume: push_bench copies a complete run to stream_<cfg>_<policy>_<tag> (no _attempt suffix)
    if (Get-ChildItem "$out/stream" -Directory -Filter "*_$tag" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "_attempt\d+$" }) {
        Log "skip $tag (complete run exists)"; return
    }
    Wait-Battery
    Log "=== $tag ($cfg) ${seconds}s"
    $pa = @("-NoProfile", "-File", $pb, "-Stage", "stream", "-ApkPath", $apk[$cfg], "-StreamConfigs", "deployed", "-StreamS", "$seconds",
        "-CoolSkinC", "34", "-CoolHeadroomStableS", "120", "-CoolMaxMin", "45", "-MaxAttempts", "1", "-Clip", $(if ($seconds -le 600) { "D:/FA26AI71_d4/phone_e5/clips/a73_130656_10min.mp4" } else { $Clip }), "-Out", $out, "-Tag", $tag) + $extra
    & pwsh @pa 2>&1 | ForEach-Object { Log "  $_" }
}

Log "QUEUE START A7=$(-not $SkipA7) rounds=$($Rounds -join ',')"
if (-not $SkipA7) {
    foreach ($t in "xnnpack4", "xnnpack3") {
        foreach ($s in "on", "off") {
            Run-Stream "Aplus" "A7_${t}_spin$s" 600 @("-ThermalPolicy", "app", "-LaneMode", "async", "-LaneThreads", $t, "-LaneSpin", $s, "-YuvPath", "direct")
        }
    }
    & $py (Join-Path $PSScriptRoot "lane_release_a7_choice.py") --stream-dir "$out/stream" --out "$Root\a7_choice.json" 2>&1 | ForEach-Object { Log "  $_" }
}
$choice = Get-Content "$Root\a7_choice.json" -Raw | ConvertFrom-Json
Log "A7 choice lane_threads=$($choice.lane_threads) lane_spin=$($choice.lane_spin)"
$plus = @("-LaneMode", "async", "-LaneThreads", $choice.lane_threads, "-LaneSpin", $choice.lane_spin, "-YuvPath", "direct")
$cfgArgs = @{
    baseline = @("-ThermalPolicy", "app")
    A        = @("-ThermalPolicy", "app", "-LaneMode", "async", "-LaneThreads", "xnnpack4")
    Aplus    = @("-ThermalPolicy", "app") + $plus
    Aplus_v7 = @("-ThermalPolicy", "app_v7") + $plus
}
$order = @{ 1 = @("baseline", "A", "Aplus", "Aplus_v7"); 2 = @("Aplus_v7", "Aplus", "A", "baseline"); 3 = @("baseline", "A", "Aplus", "Aplus_v7") }
foreach ($r in $Rounds) {
    foreach ($c in $order[$r]) { Run-Stream $c "${c}_r$r" 1200 $cfgArgs[$c] }
}
Log "QUEUE DONE"
