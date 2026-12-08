<#
Handoff 2026-11-12 (see docs/reports/app/app_fps_v1.md): prepare a new Windows machine for the AdasTest FPS work.
  pwsh scripts/handoff/setup_new_machine.ps1 -Bundle <dir with the Drive files> -DataRoot <data dir> [-SkipBuild] [-CheckOnly]
1. checks tools: git, JDK 17 (java), Android SDK (ANDROID_HOME / ANDROID_SDK_ROOT or local.properties), adb, Python 3.11;
2. checks the three bundle parts against tar_sha256.json, extracts them into -DataRoot, checks every file against sha256_manifest.json;
3. copies the model assets into apps/android/app/src (gitignored), sets the user env var ADAS_DATA_ROOT = -DataRoot;
4. unless -SkipBuild: gradle unit tests + assembleAdastestDebug (pytest of tests/phone: printed command, run it in a venv).
-CheckOnly: steps 1-2 on an already extracted -DataRoot (no extract, no copy, no env, no build).
#>
param(
    [string]$Bundle = "",
    [Parameter(Mandatory)] [string]$DataRoot,
    [switch]$SkipBuild,
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$DataRoot = [IO.Path]::GetFullPath($DataRoot)   # stored in a user env var: never relative
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$fail = 0
function Check([string]$what, [scriptblock]$test, [string]$fix) {
    try { $r = & $test; if ($r) { Write-Output "OK   $what $r" } else { throw "no" } }
    catch { Write-Output "FAIL $what -> $fix"; $script:fail++ }
}

Check "git" { (git --version) } "winget install -e --id Git.Git"
Check "JDK 17" { $v = (& java -version 2>&1 | Select-Object -First 1); if ("$v" -match '"17\.') { $v } else { throw $v } } "install Temurin 17 (winget install -e --id EclipseAdoptium.Temurin.17.JDK), set JAVA_HOME"
Check "Android SDK" { $s = $env:ANDROID_HOME, $env:ANDROID_SDK_ROOT | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $s -and (Test-Path "$Repo/apps/android/local.properties")) { $s = (Select-String "$Repo/apps/android/local.properties" -Pattern '^sdk.dir=(.*)').Matches.Groups[1].Value }
    $s } "install Android Studio / cmdline-tools, set ANDROID_HOME or apps/android/local.properties sdk.dir"
Check "adb" { if ($env:ADB -and (Test-Path $env:ADB)) { $env:ADB } else { (Get-Command adb -ErrorAction Stop).Source } } "add <sdk>/platform-tools to PATH or set env ADB"
Check "Python 3.11" { $v = ""; try { $v = (& py -3.11 --version 2>&1) } catch { }; if ("$v" -notmatch '3\.11') { try { $v = (& python --version 2>&1) } catch { } }; if ("$v" -match '3\.11') { $v } else { throw "$v" } } "winget install -e --id Python.Python.3.11"

if (-not $CheckOnly) {
    if (-not $Bundle) { throw "-Bundle is required unless -CheckOnly" }
    $parts = Get-Content (Join-Path $Bundle "tar_sha256.json") -Raw | ConvertFrom-Json
    foreach ($p in $parts) {
        $f = Join-Path $Bundle $p.name
        $h = (Get-FileHash $f).Hash.ToLower()
        if ($h -ne $p.sha256) { throw "part $($p.name) sha256 $h != $($p.sha256) (download again)" }
        Write-Output "OK   part $($p.name)"
    }
    New-Item -ItemType Directory -Force $DataRoot | Out-Null
    tar -xf (Join-Path $Bundle "app_fps_handoff_20261112_assets.tar") -C $DataRoot
    tar -xf (Join-Path $Bundle "app_fps_handoff_20261112_data.tar") -C $DataRoot
    Expand-Archive -Force (Join-Path $Bundle "app_fps_handoff_20261112_docs_local.zip") (Join-Path $DataRoot "docs_local")
    Copy-Item (Join-Path $Bundle "sha256_manifest.json") $DataRoot -Force
}

$man = Get-Content (Join-Path $DataRoot "sha256_manifest.json") -Raw | ConvertFrom-Json
$bad = 0
foreach ($e in $man.files) {
    if ($e.path -eq "sha256_manifest.json") { continue }
    $f = Join-Path $DataRoot $e.path
    if (-not (Test-Path -LiteralPath $f) -or (Get-FileHash -LiteralPath $f).Hash.ToLower() -ne $e.sha256) { Write-Output "FAIL file $($e.path)"; $bad++ }
}
Write-Output ("{0} files: {1} bad" -f $man.files.Count, $bad)
$fail += $bad

if (-not $CheckOnly -and $fail -eq 0) {
    Copy-Item -Recurse -Force (Join-Path $DataRoot "assets/*") (Join-Path $Repo "apps/android/app/src/")
    [Environment]::SetEnvironmentVariable("ADAS_DATA_ROOT", $DataRoot, "User")
    $env:ADAS_DATA_ROOT = $DataRoot
    Write-Output "OK   assets copied, ADAS_DATA_ROOT=$DataRoot (user env)"
    if (-not $SkipBuild) {
        Push-Location (Join-Path $Repo "apps/android")
        try {
            & ./gradlew.bat :app:testAdastestDebugUnitTest :app:testProtoDebugUnitTest :app:testMarkingDebugUnitTest :app:assembleAdastestDebug
            if ($LASTEXITCODE -ne 0) { $fail++; Write-Output "FAIL gradle build / tests" } else { Write-Output "OK   gradle build + unit tests" }
        } finally { Pop-Location }
        Write-Output "pytest needs a venv with numpy pandas scipy pytest: py -3.11 -m venv .venv; .venv/Scripts/pip install numpy pandas scipy pytest; .venv/Scripts/python -m pytest -q tests/phone/test_app_test_scripts.py"
    }
}
if ($fail) { Write-Output "SETUP: $fail problem(s)"; exit 1 } else { Write-Output "SETUP: OK" }
