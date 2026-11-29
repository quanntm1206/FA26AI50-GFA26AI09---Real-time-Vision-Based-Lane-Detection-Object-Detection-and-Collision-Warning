<#
amendment 58 addendum 58c (phone overnight), battery only.
  pwsh scripts/phone/run_a58c_overnight.ps1 -Stage A   # sustained 10 min per variant op_qdq_htp, app_lane_htp, app_det (order fwd, then reverse if battery >= 40 %)
  pwsh scripts/phone/run_a58c_overnight.ps1 -Stage B   # flowpilot f2 supercombo (QDQ on QNN HTP w/ CPU fallback, fp32 ORT CPU) vs app_det, 30 s warm-up + 3 x 300, ABC / CBA
  pwsh scripts/phone/run_a58c_overnight.ps1 -Stage cleanup
Models are pushed to /sdcard/Android/data/com.fa26ai71.adastest/files/opbench and deleted by -Stage cleanup (also run at the end of A / B).
Never benches on a charger (AC / USB / wireless / dock): writes CHARGER_NOTE.txt and exits 3. Stops below 25 %. Cool-down: waits for thermal status 0 before each run.
#>
param(
    [ValidateSet("A", "B", "cleanup")] [string]$Stage = "A",
    [string]$Device = "192.168.101.13:5555",
    [string]$Out = "E:/week_runs/a58/level3_overnight",
    [int]$DurationS = 600,
    [int]$CoolMaxMin = 45,
    [string]$Adb = "E:/Android/Sdk/platform-tools/adb.exe"
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.adastest"
$dir = "/sdcard/Android/data/$pkg/files/opbench"
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
# tag -> variant (OpBenchPlan.VARIANTS), model file name on the phone, local source
$M = @{
    op_qdq_htp   = @{ v = "op_qdq_htp";   f = "supercombo_qdq_u16_pc.onnx";                        src = "E:/week_runs/a58/level3/supercombo_qdq_u16_pc.onnx" }
    app_lane_htp = @{ v = "app_lane_htp"; f = "ufldv2s800_student_a13d2_qdq_u16_pc.onnx";          src = "$repo/apps/android/app/src/marking2/assets/models/ufldv2s800_student_a13d2_qdq_u16_pc.onnx" }
    app_det      = @{ v = "app_det";      f = "yolo11n_e5_544x960_fp16_dd.tflite";                 src = "$repo/apps/android/app/src/proto/assets/models/yolo11n_e5_544x960_fp16_dd.tflite" }
    fp_qdq_htp   = @{ v = "op_qdq_htp";   f = "flowpilot_f2_qdq_u16_pc.onnx";                      src = "$Out/flowpilot/flowpilot_f2_qdq_u16_pc.onnx" }
    fp_fp32_cpu  = @{ v = "op_fp32_cpu";  f = "flowpilot_f2_fp32.onnx";                            src = "E:/ext/flowpilot/selfdrive/assets/models/f2/supercombo.onnx" }
}
New-Item -ItemType Directory -Force "$Out/raw" | Out-Null
function Sh([string]$c) { return @(& $Adb -s $Device shell $c 2>$null) }
function Log([string]$m) { $l = "$(Get-Date -Format o) $m"; Write-Output $l; Add-Content "$Out/run_$Stage.log" $l -Encoding utf8 }

function Get-State {
    $b = (Sh "dumpsys battery") -join "`n"
    $powered = @("AC", "USB", "Wireless", "Dock") | Where-Object { $b -match "(?m)^\s*$_ powered: true" }
    $lvl = [int]([regex]::Match($b, "(?m)^\s*level: (\d+)").Groups[1].Value)
    $th = (Sh "dumpsys thermalservice") -join "`n"
    $st = [int]([regex]::Match($th, "Thermal Status: (\d+)").Groups[1].Value)
    $skin = [regex]::Match($th, "mValue=([\d.]+), mType=3, mName=SKIN").Groups[1].Value
    $bat = [regex]::Match($th, "mValue=([\d.]+), mType=2, mName=BAT,").Groups[1].Value
    [pscustomobject]@{ powered = @($powered); level = $lvl; thermal = $st; skin = $(if ($skin) { [double]$skin } else { $null }); bat = $(if ($bat) { [double]$bat } else { $null }); t = (Get-Date -Format o) }
}
function Fmt($s) { "battery=$($s.level)% powered=[$($s.powered -join ',')] thermal=$($s.thermal) skin=$($s.skin) bat_c=$($s.bat)" }
function Cleanup { Sh "am force-stop $pkg; rm -rf $dir" | Out-Null; Log "cleanup: pushed models deleted from $dir" }
function Stop-OnCharger($s, [string]$where) {
    $msg = "STOP: phone is powered ($($s.powered -join ',')) at $where $(Get-Date -Format o). Bench is battery only."
    Set-Content "$Out/CHARGER_NOTE.txt" $msg -Encoding utf8
    Log $msg; Cleanup; exit 3
}
function Wait-Gate([string]$name) {
    $t0 = Get-Date
    while ($true) {
        $s = Get-State
        if ($s.powered.Count -gt 0) { Stop-OnCharger $s "gate $name" }
        if ($s.level -lt 25) { Log "STOP battery $($s.level)% < 25 at $name"; Cleanup; exit 4 }
        if ($s.thermal -eq 0) { return @{ s = $s; cool_s = [int]((Get-Date) - $t0).TotalSeconds } }
        if (((Get-Date) - $t0).TotalMinutes -gt $CoolMaxMin) { Log "STOP thermal $($s.thermal) not 0 within $CoolMaxMin min before $name"; Cleanup; exit 5 }
        Start-Sleep -Seconds 20
    }
}
function Push-Models([string[]]$tags) {
    Sh "mkdir -p $dir" | Out-Null
    foreach ($t in $tags) { & $Adb -s $Device push $M[$t].src "$dir/$($M[$t].f)" 2>&1 | Out-Null; Log "pushed $($M[$t].f)" }
}
function Invoke-Op([string]$tag, [int]$durS, [int]$timeoutMin) {
    $m = $M[$tag]
    Sh "rm -f $dir/$tag.json $dir/DONE_$tag; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
    $extra = if ($durS -gt 0) { "--es op_duration_s $durS" } else { "" }
    & $Adb -s $Device shell "am start -S -W -n $pkg/com.fa26ai71.adas.proto.BenchActivity --es op_variant $($m.v) --es op_file $($m.f) --es op_tag $tag $extra" | Out-Null
    $samples = New-Object System.Collections.Generic.List[object]
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Seconds 10
        $s = Get-State; $samples.Add($s)
        if ($s.powered.Count -gt 0) { $samples | ConvertTo-Json -Depth 4 | Set-Content "$Out/raw/$tag.samples.json" -Encoding utf8; Stop-OnCharger $s "$tag (mid-run)" }
        if ($s.level -lt 25) { Sh "am force-stop $pkg" | Out-Null; Log "STOP battery $($s.level)% < 25 mid-run $tag"; Cleanup; exit 4 }
        if ((Sh "ls $dir/DONE_$tag") -match "DONE_") { break }
        if (((Get-Date) - $t0).TotalMinutes -gt $timeoutMin) { Sh "am force-stop $pkg" | Out-Null; throw "$tag timed out" }
    }
    & $Adb -s $Device pull "$dir/$tag.json" "$Out/raw/$tag.json" | Out-Null
    $samples | ConvertTo-Json -Depth 4 | Set-Content "$Out/raw/$tag.samples.json" -Encoding utf8
    Sh "logcat -d" | Set-Content "$Out/raw/$tag.logcat.txt" -Encoding utf8
    Sh "am force-stop $pkg" | Out-Null
}
function Run-One([string]$name, [string]$tag, [int]$durS, [int]$timeoutMin) {
    $raw = "$Out/raw/$name.json"
    if (Test-Path $raw) { Log "SKIP $name (exists)"; return }
    $g = Wait-Gate $name
    Log "START $name variant=$($M[$tag].v) file=$($M[$tag].f) cooldown_wait_s=$($g.cool_s) $(Fmt $g.s)"
    $M[$tag].name = $name
    $saved = $M[$tag].Clone(); $M[$name] = $saved
    Invoke-Op $name $durS $timeoutMin
    $e = Get-State
    $r = Get-Content $raw -Raw | ConvertFrom-Json
    Log "END   $name ok=$($r.ok) error=$($r.error) refused=$($r.refused) ep=$($r.ep) htp_strict_ok=$($r.htp_strict_ok) $(Fmt $e)"
}

if ($Stage -eq "cleanup") { Cleanup; exit 0 }
$s0 = Get-State
Log "stage $Stage start $(Fmt $s0)"
if ($s0.powered.Count -gt 0) { Stop-OnCharger $s0 "stage start" }

if ($Stage -eq "A") {
    $v = @("op_qdq_htp", "app_lane_htp", "app_det")
    Push-Models $v
    foreach ($t in $v) { Run-One "A_$($t)_fwd" $t $DurationS 25 }
    $s = Get-State
    if ($s.level -ge 40) {
        foreach ($t in $v[2..0]) { Run-One "A_$($t)_rev" $t $DurationS 25 }
    } else { Log "reverse pass skipped: battery $($s.level)% < 40" }
    Cleanup
    Log "STAGE A DONE"
} else {
    $v = @("fp_qdq_htp", "fp_fp32_cpu", "app_det")
    foreach ($t in $v) { if (-not (Test-Path $M[$t].src)) { throw "missing $($M[$t].src)" } }
    Push-Models $v
    $p = 0
    $passes = @(, @($v)) + @(, @($v[2..0]))
    foreach ($pass in $passes) {
        $p++
        foreach ($t in $pass) { Run-One "B_${t}_p$p" $t 0 25 }
    }
    Cleanup
    Log "STAGE B DONE"
}
