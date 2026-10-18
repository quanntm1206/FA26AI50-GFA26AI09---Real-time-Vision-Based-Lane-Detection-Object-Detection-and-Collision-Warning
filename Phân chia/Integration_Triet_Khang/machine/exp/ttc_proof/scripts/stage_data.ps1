# stage_data.ps1 — disk-staged cleanup helper for low-disk machines
param(
  [ValidateSet('list','disk','plan','cleanup','verify-A')]
  [string]$Action = 'list',
  [ValidateSet('A','A2','B','C','all-ttc')]
  [string]$Stage = 'A',
  [string]$DataRoot = 'D:\adas_rtx4060\ttc_proof\data',
  [string]$CrashPackName = 'crash_v2_20261016',
  [double]$MinFreeGB = 15,
  [switch]$Confirm
)
$ErrorActionPreference = 'Stop'
$CrashRoot = Join-Path $DataRoot $CrashPackName
function Get-FreeGB([string]$PathHint) {
  $letter = 'D'
  if ($PathHint -match '^[A-Za-z]:') { $letter = $PathHint.Substring(0,1) }
  $drive = Get-PSDrive -Name $letter -ErrorAction SilentlyContinue
  if (-not $drive) { return $null }
  return [math]::Round(($drive.Free / 1GB), 2)
}
function Show-Stages {
  Write-Output 'Stage map (see DISK_STAGED_WORKFLOW.md):'
  Write-Output '  A   TTC core     ~520-600 MB   crash_v2'
  Write-Output '  A2  TTC C1       ~+30 MB       optional/'
  Write-Output '  B   Tracker P2   large         KITTI training/'
  Write-Output '  C   Object/det   multi-GB      bdd100k zip'
  Write-Output 'Rule: finish stage -> save results to git -> cleanup -> next stage.'
}
switch ($Action) {
  'list' { Show-Stages; break }
  'disk' {
    $free = Get-FreeGB $DataRoot
    Write-Output ("DataRoot=$DataRoot")
    Write-Output ("CrashRootExists=" + (Test-Path -LiteralPath $CrashRoot))
    Write-Output ("FreeGB=$free MinFreeGB=$MinFreeGB")
    if ($null -ne $free -and $free -lt $MinFreeGB) {
      Write-Output 'PLAN: free < MinFreeGB -> staged workflow (A then cleanup then B).'
    }
    break
  }
  'plan' {
    Show-Stages
    $free = Get-FreeGB $DataRoot
    Write-Output ("FreeGB=$free")
    Write-Output 'Recommended order if low disk:'
    Write-Output '  1) Ensure results/ for stage A in git (ARTIFACT_INDEX.md)'
    Write-Output '  2) .\stage_data.ps1 -Action cleanup -Stage A -Confirm'
    Write-Output '  3) Download stage B (KITTI) only; work exp/tracking-p2'
    Write-Output '  4) Cleanup B before stage C (BDD zip)'
    break
  }
  'verify-A' {
    $pyExe = 'D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe'
    $script = Join-Path $PSScriptRoot 'verify_crash_pack.py'
    if (-not (Test-Path -LiteralPath $script)) { throw "missing $script" }
    $out = Join-Path $DataRoot 'crash_pack_verify_staged.json'
    & $pyExe $script --root $CrashRoot --out $out
    break
  }
  'cleanup' {
    if (-not $Confirm) { throw 'Refusing cleanup without -Confirm' }
    switch ($Stage) {
      'A' {
        if (-not (Test-Path -LiteralPath $CrashRoot)) { Write-Output ("Nothing to delete: $CrashRoot"); break }
        Write-Output ("Deleting $CrashRoot ...")
        Remove-Item -LiteralPath $CrashRoot -Recurse -Force
        Write-Output 'Deleted stage A crash pack.'
      }
      'A2' {
        $opt = Join-Path $CrashRoot 'optional'
        if (Test-Path -LiteralPath $opt) { Remove-Item -LiteralPath $opt -Recurse -Force; Write-Output 'Deleted optional/ (A2).' }
        else { Write-Output 'optional/ already absent.' }
      }
      'all-ttc' {
        if (Test-Path -LiteralPath $CrashRoot) { Remove-Item -LiteralPath $CrashRoot -Recurse -Force; Write-Output 'Deleted full crash pack.' }
      }
      'B' { Write-Output 'Stage B: delete local KITTI training/ manually after P2 artifacts saved.'; break }
      'C' { Write-Output 'Stage C: do not delete sealed result_*.json / best.pt.'; break }
    }
    break
  }
}
