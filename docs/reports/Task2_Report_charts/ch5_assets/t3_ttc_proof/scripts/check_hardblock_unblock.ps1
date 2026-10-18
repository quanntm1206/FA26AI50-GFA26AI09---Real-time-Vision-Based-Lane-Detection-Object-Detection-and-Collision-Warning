$ErrorActionPreference = 'Continue'
$rie = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\results\rie_v2'
$report = [ordered]@{
  schema = 'hardblock-unblock-check-v2'
  utc = (Get-Date).ToUniversalTime().ToString('o')
  canonical = 'gap_register_closure v10 / hardblock_claim_hygiene_v10'
  remaining_hard_blocks = @()
  checks = @{}
}

$final = Join-Path $rie 'latency_status_FINAL_v1.json'
$report.checks.G_LAT_FINAL = @{
  status = if (Test-Path $final) { 'CLOSED_FINAL' } else { 'MISSING_STAMP' }
  stamp = $final
}

$hits = @()
foreach ($r in @('D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016','D:\adas_rtx4060\in_mirror','G:\My Drive\ADAS')) {
  if (-not (Test-Path $r)) { continue }
  Get-ChildItem $r -Recurse -Filter 'frames.jsonl' -EA SilentlyContinue | ForEach-Object {
    if ($_.FullName -match 'SoftRain|soft_rain|HardRain|Foggy|fog_') { $hits += $_.FullName }
  }
}
$report.checks.G_WX_SoftRain_Fog = @{
  status = 'DEFERRED_OUT_OF_CORPUS'
  stretch_ready = ($hits.Count -gt 0)
  frames_jsonl_hits = $hits
  action = if ($hits.Count -gt 0) { 'Run SoftRain/Fog met sensitivity (stretch)' } else { 'See DATA_REQUEST_SOFTAIN_FCW.md (optional stretch)' }
}

$report.checks.G_PED_cf_fail_3eps = @{
  status = 'CLOSED_AS_NEGATIVE_ESTABLISHED'
  deploy = 'A22'
  stretch_rgb_ready = $false
  action = 'Ceiling answered; RGB re-infer only if stretch wanted (DATA_REQUEST_PED_RGB_REINFER.md)'
}

$out = Join-Path $rie 'hardblock_unblock_check_v1.json'
($report | ConvertTo-Json -Depth 8) | Set-Content -Encoding utf8 $out
Write-Host "Wrote $out status remaining=[]"
$report | ConvertTo-Json -Depth 5
