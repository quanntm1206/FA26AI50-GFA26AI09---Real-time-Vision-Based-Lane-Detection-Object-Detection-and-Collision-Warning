<#
E5 phone bench on the Samsung A73 (protocol docs/reports/e5/phone_bench_protocol_v1.json).
  pwsh scripts/phone/push_bench.ps1 -Stage smoke      # 10 images per config, checks the outputs are valid
  pwsh scripts/phone/push_bench.ps1 -Stage main       # accuracy runs (resize cv2, conf 0.001) + 3 latency rounds
  pwsh scripts/phone/push_bench.ps1 -Stage grid       # phone_fps_protocol_v1: every E5 variant x backend (needs variants in the APK)
  pwsh scripts/phone/push_bench.ps1 -Stage stream -StreamConfigs 384x672_int8:gpu,deployed   # 10-min clip through AdasProto
  pwsh scripts/phone/push_bench.ps1 -Stage cleanup    # deletes the bench images, outputs and clips from the phone
Needs: the proto debug APK built (gradlew :app:assembleProtoDebug), USB debugging allowed on the phone, sets made by
e5_phone_bench.py prepare. Results land in <Out>/<label>/results.json. Images are deleted from the phone by -Stage cleanup.
#>
param(
    [ValidateSet("smoke", "main", "grid", "parity", "stream", "lane", "cleanup")] [string]$Stage = "smoke",
    [string]$Variants = "D:/FA26AI71_d4/phone_e5/variants/variants.json",
    [string]$Clip = "D:/FA26AI71_d4/phone_e5/clips/a73_130656_10min.mp4",
    [string[]]$StreamConfigs = @(),     # "<variant>:<gpu|cpu>" or "deployed"
    [int]$StreamS = 600,
    [ValidateSet("app", "app_v1", "app_v2", "app_v3", "app_v4", "app_v5", "app_v6", "app_v7", "uncapped")] [string]$ThermalPolicy = "uncapped",   # uncapped = lift the app FPS caps (capability); app = the app's own policy
    [int]$CoolMaxMin = 30,
    [string]$ParityVariant = "544x960_int8",
    [ValidateSet("on", "off")] [string]$Lane = "on",
    # phone_lane_fps_protocol_v1 (stream stage)
    [ValidateSet("sync", "async")] [string]$LaneMode = "sync",
    [string]$LaneModel = "clrnet800",
    [string]$LaneThreads = "default",
    [ValidateSet("on", "off")] [string]$LaneSpin = "on",
    [ValidateSet("direct", "jpeg")] [string]$YuvPath = "direct",
    [int]$YuvCompare = 0,   # first N frames: log direct vs JPEG conversion diff (yuv_compare.csv)   # replay frame conversion (phone_lane_release_protocol_v1 A4)
    [double]$CoolSkinC = 36.0,   # release protocol v1: 33
    [int]$CoolHeadroomStableS = 0,   # release protocol v1: 300 (thermal NONE + SKIN held this long)
    [string]$ApkPath = "",   # install this APK before the stream stage (baseline = old release build)
    [string]$Tag = "",
    [int]$MaxAttempts = 3,             # 1 = official attempt1 only (phone_lane_fps_protocol_v1 amendment 3)
    [string[]]$LaneModels = @(),       # -Stage lane: lane_model values (LaneVariants)
    [string]$Sets = "D:/FA26AI71_d4/phone_e5/sets",
    [string]$Out = "D:/FA26AI71_d4/phone_e5/runs",
    [string]$Apk = "$PSScriptRoot/../../apps/android/app/build/outputs/apk/proto/debug/app-proto-debug.apk",
    [int]$Rounds = 3,
    [int]$CooldownS = 60,
    # app_test_protocol_v1: adb path and app package are parameters (defaults = the old hard-coded values)
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { "E:/Android/Sdk/platform-tools/adb.exe" }),
    [string]$Package = "com.fa26ai71.adasproto",
    [string]$AppDir = "AdasProto",          # log folder of the flavor (BuildConfig.APP_DIR): AdasTest for com.fa26ai71.adastest
    [string[]]$ExtraEs = @(),               # extra string extras for the stream stage, "key=value" (range=fuc, ttc=ekf_h, ...)
    [switch]$NoInstall                      # the APK is already installed (skip adb install)
)
$ErrorActionPreference = "Stop"
$adb = $Adb
$pkg = $Package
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
    if ($x.det_model -and $x.det_model -ne "yolov8s_int8_320") {
        $parts = @($x.det_model)
        if ($x.det_variant) { $parts += $x.det_variant }
        $parts += $(if ($x.det_backend) { $x.det_backend } else { "cpu" })
        if ($x.gpu_opts -and $x.gpu_opts -ne "default") { $parts += $x.gpu_opts }
        $tag += ($parts -join "_")
    }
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
    if (Test-Path (Join-Path (Join-Path $Out $label) "results.json")) { Write-Output "SKIP $label (results exist)"; return }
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
        if (-not (& $adb shell "pidof $pkg" 2>$null) -and ((Get-Date) - $t0).TotalSeconds -gt 20) {
            $err = (& $adb logcat -d -t 400 2>$null | Select-String -Pattern "AdasBench|AndroidRuntime" | Select-Object -Last 4) -join " | "
            throw "${label}: app exited without DONE ($err)"
        }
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
    RunAs "rm -rf files/bench/bdd_val330* files/bench/culane_val330* files/bench_out/bdd_val330* files/bench_out/culane_val330* files/clips" | Out-Null
    Write-Output "E5 bench images and outputs deleted from the phone"
    exit 0
}

Check-Device
if (-not $NoInstall) { Adb @("install", "-r", (Resolve-Path $Apk)) | Out-Null }
Adb @("shell", "svc power stayon true") | Out-Null

if ($Stage -eq "smoke") {
    $Out = Join-Path $Out "smoke"
    $b = Make-SmokeSet "bdd_val330"; Push-Set "bdd_val330_smoke10" $b
    $c = Make-SmokeSet "culane_val330"; Push-Set "culane_val330_smoke10" $c
    foreach ($k in $latDet.Keys) { Run-One "bdd_smoke_$k" "bdd_val330_smoke10" $latDet[$k] }
    foreach ($k in $latLane.Keys) { Run-One "culane_smoke_$k" "culane_val330_smoke10" $latLane[$k] }
    exit 0
}

if ($Stage -eq "grid") {   # phone_fps_protocol_v1: every variant x backend once, conf 0.30, resize android
    $Out = Join-Path $Out "grid"
    Push-Set "bdd_val330" (Join-Path $Sets "bdd_val330")
    $vs = (Get-Content $Variants -Raw | ConvertFrom-Json).variants.PSObject.Properties | ForEach-Object { $_.Name -replace '^yolo11n_e5_|\.tflite$', '' }
    Run-One "bdd_grid_deployed_yolov8s_int8_320" "bdd_val330" @{}
    Start-Sleep -Seconds $CooldownS
    Run-One "bdd_grid_544x960_partP_gpu_default" "bdd_val330" @{ det_model = "yolo11n_tflite_544x960"; det_backend = "gpu" }
    foreach ($v in $vs) {
        foreach ($b in @("gpu", "cpu")) {
            Start-Sleep -Seconds $CooldownS
            $x = @{ det_model = "yolo11n_tflite_544x960"; det_variant = $v; det_backend = $b }
            if ($b -eq "gpu") { $x.gpu_opts = "tuned" }
            Run-One "bdd_grid_${v}_$b" "bdd_val330" $x
        }
    }
    Write-Output "GRID DONE"
    exit 0
}

if ($Stage -eq "parity") {   # accuracy run (conf 0.001, resize cv2) of one variant on both backends, for phone_bench gates A/C/D
    Push-Set "bdd_val330" (Join-Path $Sets "bdd_val330")
    foreach ($b in @("gpu", "cpu")) {
        $x = @{ det_model = "yolo11n_tflite_544x960"; det_variant = $ParityVariant; det_backend = $b; conf = "0.001"; resize = "cv2" }
        if ($b -eq "gpu") { $x.gpu_opts = "tuned" }
        Run-One "bdd_acc_${ParityVariant}_$b" "bdd_val330" $x
    }
    Write-Output "PARITY DONE"
    exit 0
}

if ($Stage -eq "lane") {   # phone_lane_fps_protocol_v1: per lane variant one accuracy run (resize cv2, gate G1) + 1 latency run
    $Out = Join-Path $Out "lane"
    Push-Set "culane_val330" (Join-Path $Sets "culane_val330")
    $LaneModels = @(($LaneModels -join ",").Split(",") | ForEach-Object { $_.Trim().Trim('"') } | Where-Object { $_ })
    foreach ($lm in $LaneModels) {
        $x = if ($lm -eq "clrnet800_int8") { @{ lane_precision = "int8" } } elseif ($lm -eq "clrnet800") { @{} } else { @{ lane_model = $lm } }
        $sfx = ""
        if ($LaneThreads -ne "default") { $x.lane_threads = $LaneThreads; $sfx = "_t$LaneThreads" }
        Run-One "culane_acc_$lm$sfx" "culane_val330" ($x + @{ resize = "cv2" })
        Start-Sleep -Seconds $CooldownS
        Run-One "culane_lat_$lm$sfx" "culane_val330" $x
        Start-Sleep -Seconds $CooldownS
    }
    Write-Output "LANE DONE"
    exit 0
}

if ($Stage -eq "stream") {   # headless AdasProto video replay, full pipeline, one run per config, 5 min cool-down
    $Out = Join-Path $Out "stream"
    if ($ApkPath) {
        # reinstall only when a different APK is on the phone (each install triggers a Play Protect scan)
        $want = (Get-FileHash $ApkPath -Algorithm SHA256).Hash.ToLower()
        $remote = (@(& $adb shell "pm path $pkg" 2>$null) | Select-Object -First 1) -replace "^package:", ""
        $have = if ($remote) { ((& $adb shell "sha256sum $($remote.Trim())" 2>$null) -split "\s+")[0] } else { "" }
        if ($have -ne $want) {
            Adb @("install", "-r", $ApkPath) | Out-Null
            $remote = (@(& $adb shell "pm path $pkg" 2>$null) | Select-Object -First 1) -replace "^package:", ""
            $now = ((& $adb shell "sha256sum $($remote.Trim())" 2>$null) -split "\s+")[0]
            if ($now -ne $want) { throw "install of $ApkPath did not take effect (Play Protect block?): phone has $now" }
            Write-Output "installed $ApkPath"
        } else { Write-Output "apk already installed ($($want.Substring(0, 12)))" }
    }
    $clipName = Split-Path $Clip -Leaf
    # pwsh -File passes "a","b" as one string: split on commas and strip quotes
    $StreamConfigs = @(($StreamConfigs -join ",").Split(",") | ForEach-Object { $_.Trim().Trim('"') } | Where-Object { $_ })
    if (-not $StreamConfigs) { throw "no -StreamConfigs" }
    Adb @("push", $Clip, "/data/local/tmp/$clipName") | Out-Null
    RunAs "mkdir -p files/clips && cp /data/local/tmp/$clipName files/clips/$clipName" | Out-Null
    Adb @("shell", "rm -f /data/local/tmp/$clipName") | Out-Null
    $logRoot = "/sdcard/Android/data/$pkg/files/$AppDir"
    foreach ($cfg in $StreamConfigs) {
      for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        # wait for the phone to cool: Android thermal status <= 1 (NONE/LIGHT) and battery <= 39.0 C, up to $CoolMaxMin min
        # phone_lane_fps_protocol_v1 amendment 2: thermal NONE and SKIN <= 36.0 C on two checks 30 s apart
        $tc = Get-Date; $okCount = 0
        while ($true) {
            $ts = [int]((@(& $adb shell "dumpsys thermalservice | grep -m1 'Thermal Status:'")[0] -replace '\D', '').Trim())
            $bt = [int]((@(& $adb shell "dumpsys battery | grep -m1 '^  temperature:'")[0] -replace '\D', '').Trim()) / 10.0
            $sk = [double]((@(& $adb shell "dumpsys thermalservice | grep -m1 'mName=SKIN'")[0] -replace '.*mValue=([0-9.]+).*', '$1'))
            $okCount = if ($ts -eq 0 -and $sk -le $CoolSkinC) { $okCount + 1 } else { 0 }
            if ($okCount -ge [math]::Max(2, [math]::Ceiling($CoolHeadroomStableS / 30) + 1)) { break }
            if (((Get-Date) - $tc).TotalMinutes -gt $CoolMaxMin) { Write-Output "  cool-down timeout (thermal $ts, skin $sk C, battery $bt C), running anyway"; break }
            Start-Sleep -Seconds 30
        }
        $extra = @("--es", "video", "clips/$clipName", "--ei", "duration_s", "$StreamS", "--es", "thermal_policy", $ThermalPolicy, "--es", "lane", $Lane,
            "--es", "lane_mode", $LaneMode, "--es", "lane_model", $LaneModel, "--es", "lane_threads", $LaneThreads, "--es", "lane_spin", $LaneSpin, "--es", "yuv_path", $YuvPath, "--ei", "yuv_compare", "$YuvCompare")
        foreach ($kv in @(($ExtraEs -join ",").Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
            $k, $val = $kv.Split("=", 2); $extra += @("--es", $k, $val)
        }
        if ($cfg -ne "deployed") {
            $v, $b = $cfg.Split(":")
            $extra += @("--es", "det_model", "yolo11n_tflite_544x960", "--es", "det_variant", $v, "--es", "det_backend", $b, "--es", "gpu_opts", "tuned")
        }
        $before = (& $adb shell "ls $logRoot" 2>$null) -join " "
        $chg = (@(& $adb shell "dumpsys battery | grep -m1 '  status:'")[0] -replace '\D', '').Trim()
        Write-Output "STREAM $cfg attempt $attempt thermal=$ts skin=$sk C battery=$bt C battery_status=$chg (2 charging, 4 not charging) $(Get-Date -Format HH:mm:ss)"
        # unplugged runs: the screen times out during cool-down (no stay-awake-while-plugged); wake + unlock (swipe lock only)
        # before launching, the app then holds FLAG_KEEP_SCREEN_ON for the run
        Adb @("shell", "input", "keyevent", "KEYCODE_WAKEUP") | Out-Null
        Adb @("shell", "wm", "dismiss-keyguard") | Out-Null
        Adb (@("shell", "am", "start", "-S", "-W", "-n", "$pkg/com.fa26ai71.adas.proto.ProtoActivity") + $extra) | Out-Null
        # host-side thermal log: Android thermal status + chip/skin temperatures every 10 s (the app cannot read them)
        $hostRows = @("host_utc,elapsed_realtime_ns,thermal_status,AP_c,SKIN_c,BAT_c,PA_c,current_now_ma,voltage_mv,level,usb_powered")
        $tEnd = (Get-Date).AddSeconds($StreamS + 30)
        while ((Get-Date) -lt $tEnd) {
            $th = @(& $adb shell "dumpsys thermalservice" 2>$null)
            $st = (($th | Select-String -Pattern "Thermal Status:" | Select-Object -First 1).Line -replace "\D", "")
            $cache = $th | Select-String -Pattern "Temperature\{mValue=([0-9.]+), mType=\d+, mName=(\w+)"
            $tv = @{}
            foreach ($m in $cache) { $n = $m.Matches[0].Groups[2].Value; if (-not $tv.ContainsKey($n)) { $tv[$n] = $m.Matches[0].Groups[1].Value } }
            $er = (@(& $adb shell "cat /proc/uptime" 2>$null)[0] -split " ")[0]
            # battery current from dumpsys (A73: mA, discharge negative); works for every APK, incl. the old baseline
            $bs = @(& $adb shell "dumpsys battery" 2>$null)
            $bv = { param($k) (($bs | Select-String -Pattern "^\s+$k" | Select-Object -First 1).Line -split ":")[-1].Trim() }
            $hostRows += "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f (Get-Date).ToUniversalTime().ToString("o"), [int64]([double]$er * 1e9), $st, $tv["AP"], $tv["SKIN"], $tv["BAT"], $tv["PA"],
                (& $bv "current now"), (& $bv "voltage"), (& $bv "level"), (& $bv "USB powered")
            Start-Sleep -Seconds 10
        }
        $dirs = (& $adb shell "ls $logRoot" 2>$null) | Where-Object { $_ -and ($before -notmatch [regex]::Escape($_.Trim())) }
        $new = ($dirs | Sort-Object | Select-Object -Last 1).Trim()
        if (-not $new) { throw "stream $cfg wrote no run log" }
        for ($i = 0; $i -lt 18 -and -not ((& $adb shell "ls $logRoot/$new/DONE" 2>$null) -match "DONE"); $i++) { Start-Sleep -Seconds 10 }
        $label = "stream_" + ($cfg -replace '[:]', '_') + "_$ThermalPolicy" + $(if ($Lane -eq "off") { "_laneoff" } else { "" }) + $(if ($Tag) { "_$Tag" } else { "" })
        $local = Join-Path $Out "${label}_attempt$attempt"
        New-Item -ItemType Directory -Force $local | Out-Null
        Adb @("pull", "$logRoot/$new/.", $local) | Out-Null
        $hostRows | Set-Content (Join-Path $local "thermal_host.csv") -Encoding utf8NoBOM
        Adb @("shell", "am", "force-stop", $pkg) | Out-Null
        # complete = DONE written and the frames cover >= 90 % of the requested duration (SEVERE pauses stop frame output)
        $rows = @(Import-Csv (Join-Path $local "metrics.csv"))
        $span = if ($rows.Count -gt 1) { ([double]$rows[-1].t_ns - [double]$rows[0].t_ns) / 1e9 } else { 0 }
        $ok = (Test-Path (Join-Path $local "DONE")) -and ($span -ge 0.9 * $StreamS)
        Write-Output ("  pulled {0} -> {1} frames={2} span={3:N0}s complete={4}" -f $new, $local, $rows.Count, $span, $ok)
        if ($ok) { Copy-Item -Recurse -Force $local (Join-Path $Out $label); break }
        Write-Output "  incomplete (phone too hot or paused): waiting for it to cool, then running this config again"
      }
    }
    Write-Output "STREAM DONE"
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
