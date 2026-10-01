# machine_2_medium -> yolo11 (n then s). Usage: .\run.ps1 -DatasetZip "<path>\bdd100k_det_yolo_v1.zip" [-Device 0] [-Batch 8 only if OOM]
param([Parameter(Mandatory)][string]$DatasetZip, [string]$Device = '0', [int]$Batch = 0, [switch]$SkipSmoke)
& "$PSScriptRoot\..\common\run_machine.ps1" -Machine 'machine_2_medium' -DatasetZip $DatasetZip -Device $Device -Batch $Batch -SkipSmoke:$SkipSmoke
