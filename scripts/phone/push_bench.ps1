<#
E5 phone bench on the Samsung A73 (protocol docs/reports/e5/phone_bench_protocol_v1.json).
  pwsh scripts/phone/push_bench.ps1 -Stage smoke      # 10 images per config, checks the outputs are valid
  pwsh scripts/phone/push_bench.ps1 -Stage main       # accuracy runs (resize cv2, conf 0.001) + 3 latency rounds
  pwsh scripts/phone/push_bench.ps1 -Stage cleanup    # deletes the bench images and outputs from the phone
Needs: the proto debug APK built (gradlew :app:assembleProtoDebug), USB debugging allowed on the phone, sets made by
e5_phone_bench.py prepare. Results land in <Out>/<label>/results.json. Images are deleted from the phone by -Stage cleanup.
#>
param(
    [ValidateSet("smoke", "main", "cleanup")] [string]$Stage = "smoke",
    [string]$Sets = "D:/FA26AI71_d4/phone_e5/sets",
    [string]$Out = "D:/FA26AI71_d4/phone_e5/runs",
    [string]$Apk = "$PSScriptRoot/../../apps/android/app/build/outputs/apk/proto/debug/app-proto-debug.apk",
    [int]$Rounds = 3,
    [int]$CooldownS = 60
)
$ErrorActionPreference = "Stop"
$adb = "E:/Android/Sdk/platform-tools/adb.exe"
$pkg = "com.fa26ai71.adasproto"
$act = "$pkg/com.fa26ai71.adas.proto.BenchActivity"

function Adb([string[]]$a) { $o = & $adb @a 2>&1; if ($LASTEXITCODE -ne 0) { throw "adb $($a -join ' '): $o" }; return $o }
function RunAs([string]$cmd) { return Adb @("shell", "run-as $pkg sh -c '$cmd'") }

function Check-Device {
    $dev = (& $adb devices) -match "`tdevice$"
    if (-not $dev) { throw "no device: plug the phone in, allow USB debugging" }
    $model = (Adb @("shell", "getprop ro.product.model")).Trim()
    if ($model -notmatch "A73|A736") { throw "device model '$model' is not the A73" }
    Write-Output "device $model"
}

# Output dir name, same rule as BenchRunner.run
function OutDirName([string]$set, [hashtable]$x) {
    $prec = if ($x.precision) { $x.precision } else { "int8" }
    $base = if ($prec -eq "int8") { "files/bench_out/$set" } else { "files/bench_out/${set}_$prec" }
    if ($x.lane_precision -eq "int8") { $base = "${base}_laneint8" }
    $tag = @()
    if ($x.det_model -and $x.det_model -ne "yolov8s_int8_320") { $tag += "$($x.det_model)_$(if ($x.det_backend) { $x.det_backend } else { 'cpu' })" }
    if ($x.lane_model -and $x.lane_model -ne "clrnet800") { $tag += $x.lane_model }
    if ($tag) { $base = "${base}_$($tag -join '_')" }
    return $base
}

function Push-Set([string]$set, [string]$src) {
    Adb @("shell", "rm -rf /data/local/tmp/$set") | Out-Null
    Adb @("push", $src, "/data/local/tmp/$set") | Out-Null
    RunAs "rm -rf files/bench/$set && mkdir -p files/bench && cp -r /data/local/tmp/$set files/bench/$set" | Out-Null
    Adb @("shell", "rm -rf /data/local/tmp/$set") | Out-Null
}

function Make-SmokeSet([string]$set) {
    $src = Join-Path $Sets $set
    $dst = Join-Path $env:TEMP "e5smoke/${set}_smoke10"
    Remove-Item -Recurse -Force $dst -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force (Join-Path $dst "img") | Out-Null
    $m = Get-Content (Join-Path $src "manifest.json") -Raw | ConvertFrom-Json
    $items = $m.items | Select-Object -First 10
    foreach ($it in $items) { Copy-Item (Join-Path $src $it.file) (Join-Path $dst $it.file) }
    @{ set = "${set}_smoke10"; items = @($items) } | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $dst "manifest.json") -Encoding utf8NoBOM
    return $dst
}

function Run-One([string]$label, [string]$set, [hashtable]$x) {
    $dir = OutDirName $set $x
    $extra = @()
    foreach ($k in $x.Keys) { $extra += @("--es", $k, $x[$k]) }
    RunAs "rm -rf $dir" | Out-Null
    Write-Output "RUN $label set=$set $($extra -join ' ') $(Get-Date -Format HH:mm:ss)"
    Adb (@("shell", "am", "start", "-W", "-n", $act, "--es", "set", $set) + $extra) | Out-Null
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Seconds 10
        $done = & $adb shell "run-as $pkg ls $dir/DONE" 2>$null
        if ($done -match "DONE") { break }
        if (((Get-Date) - $t0).TotalMinutes -gt 30) { throw "$label timed out" }
    }
    $local = Join-Path $Out $label
    New-Item -ItemType Directory -Force $local | Out-Null
    & $adb exec-out "run-as $pkg cat $dir/results.json" > (Join-Path $local "results.json")
    $doc = Get-Content (Join-Path $local "results.json") -Raw | ConvertFrom-Json
    $h = if ($doc.header) { $doc.header } else { $doc }
    Write-Output "  ok=$($h.ok_count) err=$($h.error_count) backend=$($h.det_backend_used) $([int]((Get-Date) - $t0).TotalSeconds) s"
    if ($h.error_count -gt 0) { throw "$label has $($h.error_count) item errors" }
}

$detAcc = @{ "acc_yolo11n_cpu" = @{ det_model = "yolo11n_tflite_544x960"; det_backend = "cpu" };
             "acc_yolo11n_gpu" = @{ det_model = "yolo11n_tflite_544x960"; det_backend = "gpu" } }
$latDet = [ordered]@{ "yolo11n_cpu" = @{ det_model = "yolo11n_tflite_544x960"; det_backend = "cpu" };
                      "yolo11n_gpu" = @{ det_model = "yolo11n_tflite_544x960"; det_backend = "gpu" };
                      "yolov8s_int8_320" = @{} }
$latLane = [ordered]@{ "clrnet640" = @{ lane_model = "clrnet640" }; "clrnet800_fp32" = @{}; "clrnet800_int8" = @{ lane_precision = "int8" } }

if ($Stage -eq "cleanup") {
    Check-Device
    RunAs "rm -rf files/bench/bdd_val330* files/bench/culane_val330* files/bench_out/bdd_val330* files/bench_out/culane_val330*" | Out-Null
    Write-Output "E5 bench images and outputs deleted from the phone"
    exit 0
}

Check-Device
Adb @("install", "-r", (Resolve-Path $Apk)) | Out-Null
Adb @("shell", "svc power stayon true") | Out-Null

if ($Stage -eq "smoke") {
    $Out = Join-Path $Out "smoke"
    $b = Make-SmokeSet "bdd_val330"; Push-Set "bdd_val330_smoke10" $b
    $c = Make-SmokeSet "culane_val330"; Push-Set "culane_val330_smoke10" $c
    foreach ($k in $latDet.Keys) { Run-One "bdd_smoke_$k" "bdd_val330_smoke10" $latDet[$k] }
    foreach ($k in $latLane.Keys) { Run-One "culane_smoke_$k" "culane_val330_smoke10" $latLane[$k] }
    exit 0
}

Push-Set "bdd_val330" (Join-Path $Sets "bdd_val330")
Push-Set "culane_val330" (Join-Path $Sets "culane_val330")
foreach ($k in $detAcc.Keys) { Run-One "bdd_$k" "bdd_val330" ($detAcc[$k] + @{ conf = "0.001"; resize = "cv2" }) }
Run-One "culane_acc_clrnet640" "culane_val330" @{ lane_model = "clrnet640"; resize = "cv2" }
for ($r = 1; $r -le $Rounds; $r++) {
    foreach ($k in $latDet.Keys) { Start-Sleep -Seconds $CooldownS; Run-One "bdd_lat_r${r}_$k" "bdd_val330" $latDet[$k] }
    foreach ($k in $latLane.Keys) { Start-Sleep -Seconds $CooldownS; Run-One "culane_lat_r${r}_$k" "culane_val330" $latLane[$k] }
}
Adb @("shell", "svc power stayon false") | Out-Null
Write-Output "MAIN DONE; run -Stage cleanup after pulling, then e5_phone_bench.py score"
