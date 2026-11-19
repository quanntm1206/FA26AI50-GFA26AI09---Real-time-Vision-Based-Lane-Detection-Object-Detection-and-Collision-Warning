[CmdletBinding()]
param(
    [string]$Apk = "",

    [string]$OutputRoot = "",

    [ValidateRange(5, 120)]
    [int]$TimeoutSeconds = 30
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
if (-not $OutputRoot) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $OutputRoot = Join-Path $repoRoot ".artifacts\a73_camera_contract_$stamp"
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
if ($LASTEXITCODE -ne 0) { throw 'Camera permission grant failed.' }

& $adb -s $serial shell am force-stop $packageId
& $adb -s $serial logcat -c
& $adb -s $serial shell am start -n $component | Set-Content -LiteralPath (Join-Path $output 'activity_start.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Activity launch failed.' }

$logcat = Join-Path $output 'camera_contract.log'
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$contractObserved = $false
do {
    Start-Sleep -Milliseconds 500
    & $adb -s $serial logcat -d -v threadtime ADAS_CAMERA_CONTRACT:I '*:S' |
        Set-Content -LiteralPath $logcat -Encoding utf8
    $contractObserved = Select-String -LiteralPath $logcat -Pattern 'a73-camera-contract-v1' -Quiet
} while (-not $contractObserved -and (Get-Date) -lt $deadline)

if (-not $contractObserved) {
    throw "ADAS_CAMERA_CONTRACT was not observed within $TimeoutSeconds seconds."
}

$report = Join-Path $output 'camera_contract_report.json'
python (Join-Path $PSScriptRoot 'extract_a73_camera_contract.py') --logcat $logcat --output $report
if ($LASTEXITCODE -ne 0) { throw 'Camera contract extraction failed.' }

$manifest = [ordered]@{
    schema = 'quan-a73-camera-contract-probe-manifest-v1'
    generated_at = (Get-Date).ToUniversalTime().ToString('o')
    serial = $serial
    apk = [ordered]@{
        path = $apkPath
        sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $apkPath).Hash.ToLowerInvariant()
    }
    report = [ordered]@{
        path = $report
        sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $report).Hash.ToLowerInvariant()
    }
    claim_scope = 'Samsung A73 CameraX runtime contract; not a calibration accuracy claim'
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $output 'manifest.json') -Encoding utf8
Write-Output "A73 camera contract probe completed: $output"
