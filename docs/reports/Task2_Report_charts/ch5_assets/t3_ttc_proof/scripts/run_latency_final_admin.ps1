#Requires -RunAsAdministrator
<#
  G-LAT FINAL unblock (elevated).
  Run from Admin PowerShell, or via Start-Process -Verb RunAs on this file.
#>
$ErrorActionPreference = 'Stop'
$OutDir = 'D:\adas_rtx4060\ttc_proof\latency_final_admin_unlock'
$Results = 'D:\adas_rtx4060\ttc_proof\afk_10h\artifacts\latency_48h\results_yolov10s_only'
$DataYaml = 'D:\adas_rtx4060\int01w\datasets\bdd100k_det_yolo\data.yaml'
$Py = 'D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe'
$Bench = 'D:\adas_rtx4060\int01w\repo\object_rv2\common\benchmark_latency.py'
$StampDoc = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\results\rie_v2'

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$pre = & nvidia-smi --query-gpu=name,clocks.current.graphics,clocks.current.memory,power.draw,pstate --format=csv
$pre | Set-Content (Join-Path $OutDir 'pre_smi.txt')

# Max clocks from device query
$q = & nvidia-smi -q -d CLOCK
$maxMatch = [regex]::Match(($q -join "`n"), 'Max Clocks\s+Graphics\s+:\s+(\d+) MHz')
$maxG = if ($maxMatch.Success) { [int]$maxMatch.Groups[1].Value } else { 3105 }
Write-Host "Locking graphics clocks to $maxG,$maxG"
$lgc = & nvidia-smi -lgc "$maxG,$maxG" 2>&1 | Out-String
$lgc | Set-Content (Join-Path $OutDir 'lgc_out.txt')
if ($lgc -match 'permission|not have permission|Insufficient') {
  @{ schema='latency-final-admin-attempt'; stamp='NOT_FINAL'; reason='lgc_denied_even_as_admin'; lgc=$lgc; utc=(Get-Date).ToUniversalTime().ToString('o') } |
    ConvertTo-Json -Depth 6 | Set-Content (Join-Path $StampDoc 'latency_final_admin_attempt.json')
  throw "nvidia-smi -lgc denied: $lgc"
}

$postLock = & nvidia-smi --query-gpu=clocks.current.graphics,clocks.current.memory,pstate --format=csv
$postLock | Set-Content (Join-Path $OutDir 'post_lock_smi.txt')

if (-not (Test-Path $DataYaml)) { throw "Missing data yaml: $DataYaml" }
if (-not (Test-Path $Results)) { throw "Missing results staging: $Results" }
if (-not (Test-Path $Bench)) { throw "Missing bench: $Bench" }

$outJson = Join-Path $OutDir 'latency_yolov10s_FINAL.json'
& $Py $Bench --results $Results --data $DataYaml --out $outJson
if ($LASTEXITCODE -ne 0) { throw "benchmark_latency failed rc=$LASTEXITCODE" }

$bench = Get-Content $outJson -Raw | ConvertFrom-Json
$p50 = $bench.models.yolov10s.total.p50
$stamp = [ordered]@{
  schema = 'latency-status-FINAL-v1'
  utc = (Get-Date).ToUniversalTime().ToString('o')
  stamp = 'FINAL'
  clocks_lock_ok = $true
  graphics_lock_mhz = $maxG
  pre_smi = $pre
  post_lock_smi = $postLock
  lgc_out = $lgc.Trim()
  bench_path = $outJson
  p50_ms = $p50
  p95_ms = $bench.models.yolov10s.total.p95
}
$stamp | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $StampDoc 'latency_status_FINAL_v1.json')
$stamp | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $OutDir 'latency_status_FINAL_v1.json')
"FINAL ok p50=$p50 ms graphics_lock=$maxG" | Set-Content (Join-Path $OutDir 'DONE.txt')
Write-Host "FINAL stamped. p50=$p50 ms"
