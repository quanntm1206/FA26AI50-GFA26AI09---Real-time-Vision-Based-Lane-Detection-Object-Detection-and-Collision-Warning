# C3 runner for the friend's machine (m2_friend). ASCII only (Windows PowerShell 5.1 and 7).
#   .\run_c3.ps1                      (YOLOv10-N seeds 29 and 43; re-run the same command to resume)
#   .\run_c3.ps1 -Work E:\d4_work     (if the D4 work dir is elsewhere)
# Reuses the fa26ai71-d4 image already built for D4 (no rebuild) and the BDD data in <Work>\data.
param([string]$Work = 'D:\d4_work', [string]$Model = 'yolov10n', [string]$Seeds = '29 43')

$ErrorActionPreference = 'Stop'
$Here = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Data = Join-Path $Work 'data'
$Out = Join-Path $Work 'out_c3'
$Logs = Join-Path $Work 'logs'
New-Item -ItemType Directory -Force -Path $Out, $Logs | Out-Null

$want = (Get-Content -LiteralPath (Join-Path $Here 'protocol.json.sha256') -Raw).Trim()
$got = (Get-FileHash -LiteralPath (Join-Path $Here 'protocol.json') -Algorithm SHA256).Hash.ToLower()
if ($got -ne $want) { Write-Host "FAIL protocol.json sha256 $got != $want (file changed; re-download the package)"; exit 1 }
$yaml = Join-Path $Data 'bdd100k_det_yolo\data_container.yaml'
if (-not (Test-Path -LiteralPath $yaml)) { Write-Host "FAIL missing $yaml (run the D4 setup step first, or pass -Work)"; exit 1 }
$img = (docker images fa26ai71-d4 --format '{{.Repository}}:{{.Tag}}' | Select-Object -First 1)
if (-not $img) { Write-Host 'FAIL no fa26ai71-d4 image. Build it once: ..\d4-train\run_jobs.ps1 -Machine m2_friend -Step build'; exit 1 }
$free = [math]::Round((Get-PSDrive -Name $Out.Substring(0, 1)).Free / 1GB, 1)
if ($free -lt 15) { Write-Host "FAIL only $free GB free on the out drive (need >= 15)"; exit 1 }
Write-Host "image $img | data $Data | out $Out | free $free GB"

$log = Join-Path $Logs ('c3_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
$dockerArgs = @('run', '--rm', '--gpus', 'all', '--shm-size', '8g',
    '-v', "${Data}:/data", '-v', "${Out}:/out", '-v', "${Here}:/c3:ro", $img,
    'python', '/c3/c3_baseline_seeds.py', '--model', $Model,
    '--data', '/data/bdd100k_det_yolo/data_container.yaml',
    '--protocol', '/c3/protocol.json', '--out', '/out') + ($Seeds -split ' ')
& docker @dockerArgs 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { Write-Host "FAIL docker exit $LASTEXITCODE (see $log). Re-run the same command to resume from last.pt."; exit $LASTEXITCODE }
Get-ChildItem $Out -Filter 'result_*.json' | ForEach-Object { Write-Host "RESULT FILE $($_.FullName)" }
Write-Host 'C3 DONE'
