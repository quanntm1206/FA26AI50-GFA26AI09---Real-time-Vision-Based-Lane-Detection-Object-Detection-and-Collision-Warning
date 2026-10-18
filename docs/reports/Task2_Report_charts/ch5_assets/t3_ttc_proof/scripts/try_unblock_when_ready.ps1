$ErrorActionPreference = 'Continue'
$doc = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof'
$rie = Join-Path $doc 'results\rie_v2'
$report = [ordered]@{
  schema = 'try-unblock-when-ready-v2'
  utc = (Get-Date).ToUniversalTime().ToString('o')
  note = 'Report hard-blocks empty (v10). This script only activates DEFERRED STRETCH data drops.'
  remaining_hard_blocks = @()
  actions = @()
}

$hits = @()
foreach ($r in @('D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016','D:\adas_rtx4060\in_mirror','G:\My Drive\ADAS')) {
  if (-not (Test-Path $r)) { continue }
  Get-ChildItem $r -Recurse -Filter 'frames.jsonl' -EA SilentlyContinue | ForEach-Object {
    if ($_.FullName -match 'SoftRain|soft_rain|HardRain|Foggy|fog_') { $hits += $_.FullName }
  }
}
$report.actions += @{
  gap = 'G-WX_SoftRain_Fog'
  class = 'DEFERRED_STRETCH'
  ready = ($hits.Count -gt 0)
  hits = $hits
  see = 'DATA_REQUEST_SOFTAIN_FCW.md'
}

$pedHits = @()
$framesRoot = 'D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames'
foreach ($ep in @('ep006_PED_ClearNoon_30kmh_0011','ep014_PED_ClearNoon_50kmh_0011','ep015_PED_ClearNight_50kmh_0011')) {
  $d = Join-Path $framesRoot $ep
  if (Test-Path $d) {
    $n = @(Get-ChildItem $d -Filter '*.jpg' -EA SilentlyContinue).Count
    if ($n -gt 0) { $pedHits += @{ episode=$ep; n_jpg=$n; path=$d } }
  }
}
$report.actions += @{
  gap = 'G-PED_cf_fail_3eps'
  class = 'NEGATIVE_CEILING_ESTABLISHED'
  stretch_rgb_ready = ($pedHits.Count -gt 0)
  hits = $pedHits
  deploy = 'A22'
  see = 'DATA_REQUEST_PED_RGB_REINFER.md'
}

$final = Join-Path $rie 'latency_status_FINAL_v1.json'
$report.actions += @{ gap='G-LAT_FINAL'; class='CLOSED_FINAL'; ready=(Test-Path $final); stamp=$final }

$out = Join-Path $rie 'try_unblock_when_ready_v1.json'
($report | ConvertTo-Json -Depth 8) | Set-Content -Encoding utf8 $out
Write-Host "Wrote $out"
$report | ConvertTo-Json -Depth 5
