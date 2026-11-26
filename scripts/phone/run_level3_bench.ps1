<#
amendment 58 step 6 (level 3): openpilot supercombo vs app models on the A73 (Hexagon HTP), battery only.
  pwsh scripts/phone/run_level3_bench.ps1 -Stage placement   # ORT verbose placement log of the supercombo QDQ on the QNN EP (CPU fallback allowed)
  pwsh scripts/phone/run_level3_bench.ps1 -Stage bench       # 4 variants x passes (ABCD, DCBA), each 30 s warm-up + 3 x 300 inferences
Models are pushed to /sdcard/Android/data/com.fa26ai71.adastest/files/opbench (never committed). Refuses to run when the phone is powered
(AC / USB / wireless / dock): a CHARGER_NOTE.txt asks the owner to unplug, nothing is benched. Start gate per variant: battery >= 25 %,
thermal status 0 (waits up to -CoolMaxMin for it). Skin / battery temperature is sampled from `dumpsys thermalservice` every 10 s.
#>
param(
    [ValidateSet("placement", "bench")] [string]$Stage = "bench",
    [string]$Device = "192.168.101.13:5555",
    [string]$Out = "E:/week_runs/a58/level3",
    [string[]]$Variants = @("op_qdq_htp", "op_fp32_cpu", "app_lane_htp", "app_det"),
    [string[]]$Jobs = @(),                     # addendum 75c: "name=variant=file" entries (other projects' models), replaces -Variants
    [int]$Passes = 2,
    [int]$CoolMaxMin = 20,
    [int]$RunTimeoutMin = 40,
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { "E:/Android/Sdk/platform-tools/adb.exe" })
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.adastest"
$dir = "/sdcard/Android/data/$pkg/files/opbench"
$files = @{ op_qdq_htp = "supercombo_qdq_u16_pc.onnx"; op_fp32_cpu = "supercombo_fp32_promoted.onnx";
            app_lane_htp = "ufldv2s800_student_a13d2_qdq_u16_pc.onnx"; app_det = "yolo11n_e5_544x960_fp16_dd.tflite" }
New-Item -ItemType Directory -Force "$Out/bench_raw" | Out-Null
function Sh([string]$c) { return @(& $Adb -s $Device shell $c 2>$null) }

function Get-State {
    $b = (Sh "dumpsys battery") -join "`n"
    $powered = @("AC", "USB", "Wireless", "Dock") | Where-Object { $b -match "(?m)^\s*$_ powered: true" }
    $lvl = [int]([regex]::Match($b, "(?m)^\s*level: (\d+)").Groups[1].Value)
    $th = (Sh "dumpsys thermalservice") -join "`n"
    $st = [int]([regex]::Match($th, "Thermal Status: (\d+)").Groups[1].Value)
    $skin = [regex]::Match($th, "mValue=([\d.]+), mType=3, mName=SKIN").Groups[1].Value
    $bat = [regex]::Match($th, "mValue=([\d.]+), mType=2, mName=BAT,").Groups[1].Value
    [pscustomobject]@{ powered = @($powered); level = $lvl; thermal = $st; skin = [double]$skin; bat = [double]$bat; t = (Get-Date -Format o) }
}
function Stop-OnCharger($s, [string]$where) {
    $msg = "STOP: phone is powered ($($s.powered -join ',')) at $where $(Get-Date -Format o). Bench is battery only. OWNER: unplug the phone (USB / wireless charger) and rerun run_level3_bench.ps1."
    Set-Content "$Out/CHARGER_NOTE.txt" $msg -Encoding utf8NoBOM
    Write-Output $msg
    Sh "am force-stop $pkg" | Out-Null
    exit 3
}
function Wait-Gate([string]$name) {
    $t0 = Get-Date
    while ($true) {
        $s = Get-State
        if ($s.powered.Count -gt 0) { Stop-OnCharger $s "gate $name" }
        if ($s.level -lt 25) { throw "battery $($s.level) % < 25 at $name" }
        if ($s.thermal -eq 0) { return $s }
        if (((Get-Date) - $t0).TotalMinutes -gt $CoolMaxMin) { throw "thermal status $($s.thermal) did not return to 0 within $CoolMaxMin min before $name" }
        Start-Sleep -Seconds 30
    }
}
function Invoke-Op([string]$variant, [string]$tag, [bool]$placement, [string]$file = "") {
    if (-not $file) { $file = $files[$variant] }
    Sh "rm -f $dir/$tag.json $dir/DONE_$tag; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
    $extra = if ($placement) { "--es op_placement 1" } else { "" }
    & $Adb -s $Device shell "am start -S -W -n $pkg/com.fa26ai71.adas.proto.BenchActivity --es op_variant $variant --es op_file $file --es op_tag $tag $extra" | Out-Null
    $samples = New-Object System.Collections.Generic.List[object]
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Seconds 10
        $s = Get-State
        $samples.Add($s)
        if ($s.powered.Count -gt 0) { Stop-OnCharger $s "$tag (mid-run)" }
        if ((Sh "ls $dir/DONE_$tag") -match "DONE_") { break }
        if (((Get-Date) - $t0).TotalMinutes -gt $RunTimeoutMin) { Sh "am force-stop $pkg" | Out-Null; throw "$tag timed out" }
    }
    & $Adb -s $Device pull "$dir/$tag.json" "$Out/bench_raw/$tag.json" | Out-Null
    $samples | ConvertTo-Json -Depth 4 | Set-Content "$Out/bench_raw/$tag.samples.json" -Encoding utf8NoBOM
    Sh "logcat -d" | Set-Content "$Out/bench_raw/$tag.logcat.txt" -Encoding utf8NoBOM
    Sh "am force-stop $pkg" | Out-Null
}

if ($Stage -eq "placement") {
    $s = Wait-Gate "placement"
    Write-Output "placement: battery $($s.level) % thermal $($s.thermal) powered=[$($s.powered -join ',')]"
    Invoke-Op "op_qdq_htp" "op_qdq_htp_placement" $true
    Get-Content "$Out/bench_raw/op_qdq_htp_placement.json" -Raw
    exit 0
}

$order = @()
if ($Jobs.Count -gt 0) { $Variants = @($Jobs | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
for ($p = 0; $p -lt $Passes; $p++) { $order += , $(if ($p % 2 -eq 0) { $Variants } else { $Variants[($Variants.Count - 1)..0] }) }
$pi = 0
foreach ($pass in $order) {
    $pi++
    foreach ($v in $pass) {
        $file = ""; $variant = $v
        if ($Jobs.Count -gt 0) { $nm, $variant, $file = $v -split "=", 3; $v = $nm }
        $tag = "${v}_p$pi"
        if (Test-Path "$Out/bench_raw/$tag.json") { Write-Output "SKIP $tag"; continue }
        $s = Wait-Gate $tag
        Write-Output "START $tag $(Get-Date -Format o) battery=$($s.level) % thermal=$($s.thermal) skin=$($s.skin) bat_c=$($s.bat) powered=[$($s.powered -join ',')]"
        Invoke-Op $variant $tag $false $file
        $e = Get-State
        $r = Get-Content "$Out/bench_raw/$tag.json" -Raw | ConvertFrom-Json
        Write-Output "END   $tag ok=$($r.ok) error=$($r.error) battery=$($e.level) % powered=[$($e.powered -join ',')]"
    }
}
Write-Output "LEVEL3 BENCH DONE $(Get-Date -Format o)"
