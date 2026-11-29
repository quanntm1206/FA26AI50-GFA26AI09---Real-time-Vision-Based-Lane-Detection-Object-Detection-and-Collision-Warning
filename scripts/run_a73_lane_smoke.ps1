[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$CalibrationProfile,

    [string]$Apk = "",

    [string]$OutputRoot = "",

    [ValidateRange(30, 7200)]
    [int]$DurationSeconds = 60,

    [ValidateRange(5, 120)]
    [int]$SampleIntervalSeconds = 30
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$adb = (Get-Command adb -ErrorAction Stop).Source
$packageId = 'com.fa26ai71.adas'
$component = "$packageId/.MainActivity"

if (-not $Apk) {
    $Apk = Join-Path $repoRoot 'android\app\build\outputs\apk\debug\app-debug.apk'
}
$apkPath = (Resolve-Path $Apk).Path
$calibrationPath = (Resolve-Path $CalibrationProfile).Path
if (-not $OutputRoot) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $OutputRoot = Join-Path $repoRoot ".artifacts\a73_lane_$stamp"
}
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
$output = (Resolve-Path $OutputRoot).Path

$deviceRows = @(& $adb devices | Select-Object -Skip 1 | Where-Object { $_ -match "\tdevice$" })
if ($deviceRows.Count -ne 1) {
    throw "Exactly one authorized adb device is required; observed $($deviceRows.Count)."
}
$serial = ($deviceRows[0] -split "\t")[0]

& $adb -s $serial shell getprop | Set-Content -LiteralPath (Join-Path $output 'device_properties.txt') -Encoding utf8
& $adb -s $serial install -r $apkPath | Set-Content -LiteralPath (Join-Path $output 'install.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'APK installation failed.' }
& $adb -s $serial shell pm grant $packageId android.permission.CAMERA

$remoteCalibration = '/data/local/tmp/adas_calibration_profile.json'
& $adb -s $serial push $calibrationPath $remoteCalibration | Set-Content -LiteralPath (Join-Path $output 'calibration_push.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Calibration upload failed.' }
& $adb -s $serial shell run-as $packageId mkdir -p files
& $adb -s $serial shell run-as $packageId cp $remoteCalibration files/calibration_profile.json
if ($LASTEXITCODE -ne 0) { throw 'Calibration installation into app storage failed.' }

& $adb -s $serial logcat -c
& $adb -s $serial shell am force-stop $packageId
& $adb -s $serial shell am start -n $component | Set-Content -LiteralPath (Join-Path $output 'launch.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Application launch failed.' }

$healthLog = Join-Path $output 'health_samples.txt'
$started = Get-Date
while (((Get-Date) - $started).TotalSeconds -lt $DurationSeconds) {
    Start-Sleep -Seconds $SampleIntervalSeconds
    $elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    "=== elapsed_seconds=$elapsed ===" | Add-Content -LiteralPath $healthLog -Encoding utf8
    & $adb -s $serial shell pidof $packageId | Add-Content -LiteralPath $healthLog -Encoding utf8
    & $adb -s $serial shell dumpsys meminfo $packageId | Select-Object -First 35 | Add-Content -LiteralPath $healthLog -Encoding utf8
    & $adb -s $serial shell dumpsys thermalservice | Select-Object -First 80 | Add-Content -LiteralPath $healthLog -Encoding utf8
    if (-not (& $adb -s $serial shell pidof $packageId)) {
        throw "Application process exited after $elapsed seconds."
    }
}

& $adb -s $serial shell screencap -p /sdcard/adas_lane_smoke.png
& $adb -s $serial pull /sdcard/adas_lane_smoke.png (Join-Path $output 'screenshot.png') | Out-Null
& $adb -s $serial shell rm /sdcard/adas_lane_smoke.png
& $adb -s $serial logcat -d -v threadtime ADAS_LANE_METRICS:I ADAS_CAMERA_CONTRACT:I '*:S' | Set-Content -LiteralPath (Join-Path $output 'lane_telemetry.log') -Encoding utf8
& $adb -s $serial logcat -d -v threadtime AndroidRuntime:E '*:S' | Set-Content -LiteralPath (Join-Path $output 'android_runtime_errors.log') -Encoding utf8

$report = Join-Path $output 'lane_runtime_report.json'
python (Join-Path $PSScriptRoot 'parse_a73_lane_telemetry.py') `
    --logcat (Join-Path $output 'lane_telemetry.log') `
    --expected-duration-seconds $DurationSeconds `
    --calibration-profile $calibrationPath `
    --output $report
if ($LASTEXITCODE -ne 0) { throw 'Lane telemetry gate failed.' }

$manifest = [ordered]@{
    schema = 'quan-a73-lane-smoke-manifest-v1'
    generated_at = (Get-Date).ToUniversalTime().ToString('o')
    serial = $serial
    duration_seconds = $DurationSeconds
    apk = [ordered]@{ path = $apkPath; sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $apkPath).Hash.ToLowerInvariant() }
    calibration = [ordered]@{ path = $calibrationPath; sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $calibrationPath).Hash.ToLowerInvariant() }
    report = [ordered]@{ path = $report; sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $report).Hash.ToLowerInvariant() }
    claim_scope = 'Samsung A73 runtime behavior; no real-world centimetre accuracy claim'
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $output 'manifest.json') -Encoding utf8
Write-Output "A73 lane run completed: $output"
