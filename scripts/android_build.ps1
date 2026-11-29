[CmdletBinding()]
param(
    [ValidatePattern('^[A-Z]$')]
    [string]$DriveLetter = 'W',

    [string[]]$Tasks = @('testDebugUnitTest', 'assembleDebug')
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$driveName = $DriveLetter.ToUpperInvariant()
$driveRoot = "${driveName}:\"
$createdMapping = $false

if (Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue) {
    if (-not (Test-Path (Join-Path $driveRoot 'archive/android_early_shell/settings.gradle.kts'))) {
        throw "Drive $driveName is already in use and does not point to this repository."
    }
} else {
    & subst.exe "${driveName}:" $repoRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to map $repoRoot to ${driveName}:"
    }
    $createdMapping = $true
}

try {
    if (-not $env:ANDROID_HOME) {
        $env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA 'Android\Sdk'
    }
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    if (-not (Test-Path $env:ANDROID_HOME)) {
        throw "Android SDK not found at $env:ANDROID_HOME"
    }

    Push-Location (Join-Path $driveRoot 'android')
    try {
        & '.\gradlew.bat' '--no-daemon' @Tasks
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
} finally {
    if ($createdMapping) {
        & subst.exe "${driveName}:" /d
    }
}
