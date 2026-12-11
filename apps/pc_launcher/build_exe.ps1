# Build one-file ADAS_Prototype.exe into -Dist (default <repo>/build/pc_launcher; the team used C:/adas_demo/app).
# Run from repo root:  powershell -ExecutionPolicy Bypass -File apps/pc_launcher/build_exe.ps1 [-Dist <folder>]
param([string]$Dist = "")
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

$dist = if ($Dist) { $Dist } else { Join-Path $RepoRoot "build/pc_launcher" }
New-Item -ItemType Directory -Force -Path $dist | Out-Null

$hasPyInstaller = $false
try {
    py -3 -m PyInstaller --version | Out-Null
    if ($LASTEXITCODE -eq 0) { $hasPyInstaller = $true }
} catch {
    $hasPyInstaller = $false
}
if (-not $hasPyInstaller) {
    Write-Host "NOTE: PyInstaller not found; installing with: py -3 -m pip install --user pyinstaller"
    Write-Host "      (no other packages will be installed)"
    py -3 -m pip install --user pyinstaller
}

py -3 -m PyInstaller `
    --onefile `
    --windowed `
    --name ADAS_Prototype `
    --distpath $dist `
    --workpath (Join-Path $env:TEMP "adas_prototype_build") `
    --specpath (Join-Path $env:TEMP "adas_prototype_build") `
    apps/pc_launcher/launcher.py

Copy-Item -Force apps/pc_launcher/launcher_config.json (Join-Path $dist "launcher_config.json")
Write-Host "Built: $dist/ADAS_Prototype.exe"
Write-Host "Config: $dist/launcher_config.json"
