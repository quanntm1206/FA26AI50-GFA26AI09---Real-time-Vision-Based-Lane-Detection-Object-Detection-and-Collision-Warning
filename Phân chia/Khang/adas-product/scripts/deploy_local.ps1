# Build/pull, start the compose stack, wait until healthy, smoke test, write deploy_logs/deploy_<utc>.log.
#   scripts/deploy_local.ps1            (-Profile gpu default; -Profile cpu for a machine without NVIDIA GPU)
# Needs: docker compose v2. DATA_DIR (from .env) must hold KITTI: DATA_DIR/KITTI/Tracking/training/image_02/*/*.png
# Twin of scripts/deploy_local.sh (same steps).
param(
    [string]$Profile = $(if ($env:PROFILE) { $env:PROFILE } else { 'gpu' }),
    [int]$WaitTimeoutS = $(if ($env:WAIT_TIMEOUT_S) { [int]$env:WAIT_TIMEOUT_S } else { 600 })
)
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force deploy_logs | Out-Null
$Log = "deploy_logs/deploy_$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')).log"
function Log($m) { $l = "[$((Get-Date).ToUniversalTime().ToString('HH:mm:ssZ'))] $m"; Write-Host $l; Add-Content -Path $Log -Value $l }
function Fail($m) { Log "FAIL: $m"; exit 1 }
function Run($cmd) { Log "> $cmd"; $o = Invoke-Expression "$cmd 2>&1" | Out-String; $o.TrimEnd() -split "`n" | ForEach-Object { Log $_.TrimEnd() }; return $LASTEXITCODE }

if (-not (Test-Path .env)) { Copy-Item .env.example .env; Log 'created .env from .env.example' }
# KEY=VALUE lines of .env (no evaluation); the process environment wins, like docker compose
Get-Content .env | ForEach-Object {
    if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=([^#]*)') {
        if (-not [Environment]::GetEnvironmentVariable($Matches[1])) { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim()) }
    }
}
$gw = if ($env:GATEWAY_PORT) { $env:GATEWAY_PORT } else { '8000' }
$fe = if ($env:FRONTEND_PORT) { $env:FRONTEND_PORT } else { '8080' }
$data = if ($env:DATA_DIR) { $env:DATA_DIR } else { './data' }
Log "profile=$Profile root=$Root"
docker info *> $null; if ($LASTEXITCODE -ne 0) { Fail 'docker daemon is not running' }

Log 'pull (registry images) then build (local images)'
if ((Run "docker compose --profile $Profile pull --ignore-buildable") -ne 0) { Log 'pull failed, building only' }
if ((Run "docker compose --profile $Profile build") -ne 0) { Fail 'build failed' }

if ((Run "docker compose --profile $Profile up -d --wait --wait-timeout $WaitTimeoutS") -ne 0) { Run "docker compose --profile $Profile ps -a" | Out-Null; Fail 'stack not healthy' }
Run "docker compose --profile $Profile ps" | Out-Null

Log 'smoke: GET /healthz'
try { $h = Invoke-RestMethod "http://localhost:$gw/healthz" -TimeoutSec 15; Log ($h | ConvertTo-Json -Compress -Depth 5) } catch { Fail "/healthz: $_" }

$img = Get-ChildItem (Join-Path $data 'KITTI/Tracking/training/image_02') -Recurse -File -Include *.png, *.jpg -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -First 1
if (-not $img) { Fail "no KITTI image under $data/KITTI/Tracking/training/image_02 (set DATA_DIR)" }
Log "smoke: POST /api/frame via frontend proxy :$fe with $($img.FullName)"
$raw = & curl.exe -fsS -F "file=@$($img.FullName)" "http://localhost:$fe/api/frame"
if ($LASTEXITCODE -ne 0) { Fail 'POST /api/frame' }
$n = ($raw | ConvertFrom-Json).objects.Count
Log "objects returned: $n"
Log ($raw.Substring(0, [Math]::Min(600, $raw.Length)))
if ($n -lt 1) { Fail 'frame returned no objects' }
Log 'OK'
