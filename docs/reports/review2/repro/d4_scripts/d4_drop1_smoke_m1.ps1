# Drop 1 rehearsal on Quan's PC: same run_jobs.ps1 the friend's agent will use (machine m1_quan, work dir on F:).
$ErrorActionPreference = 'Stop'
$Work = 'F:\d4_work'
$In = Join-Path $Work 'in'
New-Item -ItemType Directory -Force $In | Out-Null
$src = @{
    'd1_rfs_best.pt' = 'D:\FA26AI71_d4\d1_rfs_best.pt'
    'inputs.sha256.json' = 'G:\My Drive\ADAS\jobs\d4_20261020\inputs.sha256.json'
    'bdd100k_det_yolo_v2.zip' = 'E:\Đồ án\data\packages\bdd100k_det_yolo_v2.zip'
    'bdd100k_det_yolo_v2.zip.sha256.json' = 'E:\Đồ án\data\packages\bdd100k_det_yolo_v2.zip.sha256.json'
}
foreach ($k in $src.Keys) {
    $dst = Join-Path $In $k
    if (-not (Test-Path -LiteralPath $dst)) { Write-Host "copy $k"; Copy-Item -LiteralPath $src[$k] -Destination $dst }
}
$ErrorActionPreference = 'Continue'
& 'E:\wt_d4\Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1' -Machine m1_quan -Work $Work -Step all
Write-Host "== run_jobs exit $LASTEXITCODE"
