$script = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\scripts\run_latency_final_admin.ps1'
Write-Host "Requesting elevation for G-LAT FINAL..."
try {
  Start-Process -FilePath powershell.exe -Verb RunAs -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File', $script) -Wait
  $stamp = 'D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\results\rie_v2\latency_status_FINAL_v1.json'
  if (Test-Path $stamp) {
    Write-Host "SUCCESS: FINAL stamp present"
    Get-Content $stamp
  } else {
    Write-Host "No FINAL stamp after elevation (UAC denied or lock failed)."
  }
} catch {
  Write-Host "Elevation failed/cancelled: $_"
}
