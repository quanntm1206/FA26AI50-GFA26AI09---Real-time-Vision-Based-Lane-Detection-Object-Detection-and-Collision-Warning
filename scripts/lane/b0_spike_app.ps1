# B0 spike inside AdasProto (app/exp-lane-ufld-gpu build): UfldV2GpuLaneRuntime on the 330 CULane VAL bench images.
# Pushes each spike TFLite straight into the app's model cache (files/models/<sha256>.tflite, what ProtoOrt.materialize
# expects), installs -ApkPath, runs push_bench -Stage lane for the spike variants, then removes the cached spike models.
#   pwsh -File scripts/lane/b0_spike_app.ps1 -ApkPath <apk> [-Out D:/FA26AI71_lane_phone/b0_spike/app]
param(
    [Parameter(Mandatory)] [string]$ApkPath,
    [string]$Out = "D:/FA26AI71_lane_phone/b0_spike/app",
    [hashtable]$Models = @{
        "86e92096312b7e6c9c3d94b0a51065dced61cbe4fc7503a1adb80920c1842730" = "D:\FA26AI71_lane_phone\b0_spike\ufldv2s800_spike_tf\ufldv2s800_spike_float16.tflite"
        "1cb25164ef6c9380681bbeab99f673b6f9f360a318d62a8cdad3546b32648588" = "D:\FA26AI71_lane_phone\b0_spike\ufldv2s800_spike_h512_tf\ufldv2s800_spike_h512_float16.tflite"
    }
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.adasproto"
adb install -r $ApkPath | Out-Null
foreach ($sha in $Models.Keys) {
    adb push $Models[$sha] "/data/local/tmp/$sha.tflite" | Out-Null
    adb shell "run-as $pkg sh -c 'mkdir -p files/models && cp /data/local/tmp/$sha.tflite files/models/$sha.tflite'"
    adb shell "rm -f /data/local/tmp/$sha.tflite"
}
& pwsh -NoProfile -File (Join-Path $PSScriptRoot "..\phone\push_bench.ps1") -Stage lane -LaneModels ufldv2s800_spike_gpu,ufldv2s800_spike_h512_gpu -Out $Out
foreach ($sha in $Models.Keys) { adb shell "run-as $pkg rm -f files/models/$sha.tflite" }
& pwsh -NoProfile -File (Join-Path $PSScriptRoot "..\phone\push_bench.ps1") -Stage cleanup
