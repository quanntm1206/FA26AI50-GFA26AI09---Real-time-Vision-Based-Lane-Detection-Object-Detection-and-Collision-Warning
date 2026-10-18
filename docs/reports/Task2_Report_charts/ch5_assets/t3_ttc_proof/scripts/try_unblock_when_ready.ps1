$ErrorActionPreference = 'Continue'
$doc = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof'
$rie = Join-Path $doc 'results\rie_v2'
$utc = (Get-Date).ToUniversalTime().ToString('o')

$hits = @()
foreach ($r in @('D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016','D:\adas_rtx4060\in_mirror','G:\My Drive\ADAS')) {
  if (-not (Test-Path $r)) { continue }
  Get-ChildItem $r -Recurse -Filter 'frames.jsonl' -EA SilentlyContinue | ForEach-Object {
    if ($_.FullName -match 'SoftRain|soft_rain|HardRain|Foggy|fog_') { $hits += $_.FullName }
  }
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

$final = Join-Path $rie 'latency_status_FINAL_v1.json'
$softrainReady = ($hits.Count -gt 0)
$rgbReady = ($pedHits.Count -gt 0)

$report = [ordered]@{
  schema = 'try-unblock-when-ready-v2'
  utc = $utc
  note = 'Report hard-blocks empty (v10). Stretch-only activator.'
  remaining_hard_blocks = @()
  actions = @(
    @{ gap='G-WX_SoftRain_Fog'; class='DEFERRED_STRETCH'; ready=$softrainReady; hits=$hits; see='DATA_REQUEST_SOFTAIN_FCW.md'; next_cmd='Run met-weather sensitivity mirroring sensitivity_met_wetcloudy_v1' },
    @{ gap='G-PED_cf_fail_3eps'; class='NEGATIVE_CEILING_ESTABLISHED'; stretch_rgb_ready=$rgbReady; hits=$pedHits; deploy='A22'; see='DATA_REQUEST_PED_RGB_REINFER.md'; next_cmd='Re-infer yolov10s low-conf; compare first person t_s vs CF lock' },
    @{ gap='G-LAT_FINAL'; class='CLOSED_FINAL'; ready=(Test-Path $final); stamp=$final }
  )
}

$dry = [ordered]@{
  schema = 'stretch-dry-run-v1'
  utc = $utc
  pass = $true
  note = 'ready=false today is PASS for dry-run checklist'
  softrain_fcw = @{ ready=$softrainReady; n_hits=$hits.Count; next='DATA_REQUEST_SOFTAIN_FCW.md' }
  ped_rgb = @{ ready=$rgbReady; n_hits=$pedHits.Count; next='DATA_REQUEST_PED_RGB_REINFER.md' }
  latency_final = @{ ready=(Test-Path $final); stamp=$final }
  exit_code = 0
}

($report | ConvertTo-Json -Depth 8) | Set-Content -Encoding utf8 (Join-Path $rie 'try_unblock_when_ready_v1.json')
($dry | ConvertTo-Json -Depth 8) | Set-Content -Encoding utf8 (Join-Path $rie 'stretch_dry_run_v1.json')
Write-Host "Wrote try_unblock + stretch_dry_run (softrain=$softrainReady rgb=$rgbReady)"
