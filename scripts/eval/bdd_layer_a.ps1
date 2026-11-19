<#
Layer A of the phone-vs-teacher study: object detection on the BDD100K val split (7 classes).
Everything runs through wsl.exe with ~/adas_object_work/.venv/bin/python (ultralytics 8.4.x, CUDA); outputs go to E:/week_runs/eval/bdd_layer_a.

  1. bdd_val_list.py            -> bdd_val_list.txt, bdd_val_gt.json            (YOLO labels of the val split, 7 classes, pixels)
  2. teacher_cache.py images    -> teacher_images.json                          (D1 d1_rfs_best.pt, imgsz 960, conf-min 0.001)
  3. phone replica on the list  -> phone_images.json                            (D-b yolo11n E5 TFLite fp16, 544x960; see below)
  4. bdd_val_list.py --pseudo-gt-from -> teacher_pseudo_gt_c05.json             (teacher boxes with conf >= 0.5)
  5. phone_vs_teacher_object.py three times:
       teacher_vs_gt.json      teacher (conf >= 0.001) vs BDD ground truth
       phone_vs_gt.json        phone   (conf >= 0.001) vs BDD ground truth
       phone_vs_teacher.json   phone vs teacher pseudo-GT (conf >= 0.5)

Phone step: the shim (written next to the outputs as _phone_images_shim.py) runs with the E5 export venv (~/e5_export_venv, ultralytics 8.4.82
+ tensorflow; the GPU venv has no TFLite runtime and its ultralytics 8.4.171 needs ai-edge-litert). It first tries teacher_cache.run_images with
ultralytics and imgsz=[544, 960] (probe: the model loads, names contain pedestrian, a 2-image batch of synthetic zeros runs). When ultralytics
cannot run the TFLite it falls back to the PC replica of the phone path (scripts/phone/e5_phone_bench.py replica-det: TFLite interpreter, cv2
INTER_LINEAR letterbox 544x960, decode_and_nms, 300 boxes), written in the same images format.
The model is the D-b float16 TFLite of docs/reports/e5/phone_bench_protocol_v1.json (sha256 checked below). BDD test is never used.

Resumable: step 2 and 3 resume from their own partial json (a rerun skips finished images); steps 1, 4 and 5 are skipped when their
output exists, unless -Force. The script stops at the first failing step and, at the end, requires phone_vs_teacher.json to exist.

  pwsh -NoProfile -File scripts/eval/bdd_layer_a.ps1
  pwsh -NoProfile -File scripts/eval/bdd_layer_a.ps1 -OutDir E:/week_runs/eval/bdd_layer_a -Force

WSL paths given as parameters must not contain spaces or single quotes.
#>
param(
    [string]$OutDir = "E:/week_runs/eval/bdd_layer_a",
    [string]$DataYaml = "",   # WSL path; default <WSL home>/adas_object_work/datasets/bdd100k_det_yolo/data.yaml (BDD_YAML of object_rv2/e5/e5.py)
    [string]$TeacherWeights = "/mnt/d/FA26AI71_d4/d1_rfs_best.pt",
    [string]$TeacherSha256 = "f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89",
    [string]$PhoneTflite = "/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/D-b_544x960_float16.tflite",
    [string]$PhoneSha256 = "a476d2fb7f3d2dfd4122b42ab7cc14390bcc876facdff3660857e2d07928eae1",
    [string]$PhonePython = "",   # WSL path; default <WSL home>/e5_export_venv/bin/python (ultralytics 8.4.82 + tensorflow, CPU torch)
    [double]$PseudoConf = 0.5,
    [switch]$Force
)
$ErrorActionPreference = "Stop"

function ConvertTo-WslPath([string]$p) {
    $q = $p -replace '\\', '/'
    if ($q -match '^([A-Za-z]):/(.*)$') { return "/mnt/$($Matches[1].ToLower())/$($Matches[2])" }
    return $q
}

function Invoke-Wsl([string]$Cmd, [string]$What) {
    Write-Host "[$What] $Cmd"
    & wsl.exe --exec bash -c $Cmd
    if ($LASTEXITCODE -ne 0) { throw "step '$What' failed with exit code $LASTEXITCODE" }
}

function Test-Wsl([string]$Cmd) {
    & wsl.exe --exec bash -c $Cmd *> $null
    return ($LASTEXITCODE -eq 0)
}

function Get-WslOutput([string]$Cmd) {
    $o = & wsl.exe --exec bash -c $Cmd
    if ($LASTEXITCODE -ne 0) { throw "wsl command failed ($LASTEXITCODE): $Cmd" }
    return ($o | Out-String).Trim()
}

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$RepoW = ConvertTo-WslPath $Repo
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutFull = [IO.Path]::GetFullPath($OutDir)
$OutW = ConvertTo-WslPath ($OutFull -replace '\\', '/')

$Home_ = Get-WslOutput 'echo $HOME'
$Py = "$Home_/adas_object_work/.venv/bin/python"
if (-not $DataYaml) { $DataYaml = "$Home_/adas_object_work/datasets/bdd100k_det_yolo/data.yaml" }
if (-not $PhonePython) { $PhonePython = "$Home_/e5_export_venv/bin/python" }

# output files (Windows view for Test-Path, WSL view for the commands)
$names = @{
    List = "bdd_val_list.txt"; Gt = "bdd_val_gt.json"; Teacher = "teacher_images.json"; Phone = "phone_images.json"
    Pseudo = "teacher_pseudo_gt_c05.json"; TvG = "teacher_vs_gt.json"; PvG = "phone_vs_gt.json"; PvT = "phone_vs_teacher.json"
    Shim = "_phone_images_shim.py"
}
function Win($k) { Join-Path $OutFull $names[$k] }
function Lin($k) { "$OutW/$($names[$k])" }

# ---- 0. preflight: interpreter, model files and their sha256
Get-WslOutput "test -x '$Py' && echo ok" | Out-Null
foreach ($m in @(@($TeacherWeights, $TeacherSha256), @($PhoneTflite, $PhoneSha256))) {
    $got = Get-WslOutput "sha256sum '$($m[0])' | cut -c1-64"
    if ($got -ne $m[1]) { throw "sha256 of $($m[0]) is $got, expected $($m[1])" }
}
# the phone step needs a TFLite interpreter (ai_edge_litert or tensorflow); the GPU venv has neither, the E5 export venv has tensorflow
if (-not (Test-Wsl "test -x '$PhonePython' && '$PhonePython' -c 'import numpy, cv2' && ('$PhonePython' -c 'import tensorflow' || '$PhonePython' -c 'import ai_edge_litert')")) {
    throw "phone python $PhonePython is missing or cannot import numpy, cv2 and tensorflow/ai_edge_litert (build it with object_rv2/e5/make_export_venv.sh or pass -PhonePython)"
}
Write-Host "preflight ok: python $Py, phone python $PhonePython, teacher and phone model sha256 match"

# ---- 1. image list + ground truth
if ($Force -or -not ((Test-Path (Win List)) -and (Test-Path (Win Gt)))) {
    Invoke-Wsl "cd '$RepoW' && '$Py' scripts/eval/bdd_val_list.py --data-yaml '$DataYaml' --out-list '$(Lin List)' --out-gt '$(Lin Gt)'" "list+gt"
} else { Write-Host "[list+gt] exists, skipped" }

# ---- 2. teacher boxes (D1, 960, conf-min 0.001); resumable by itself
Invoke-Wsl "cd '$RepoW' && '$Py' scripts/eval/teacher_cache.py images --list '$(Lin List)' --weights '$TeacherWeights' --out '$(Lin Teacher)' --imgsz 960 --conf-min 0.001" "teacher"

# ---- 3. phone model replica (544x960); resumable by itself
$shim = @'
"""Phone replica boxes on an image list, images format of teacher_cache.py. argv: repo list weights out conf_min H W."""
import json
import os
import sys

repo, lst, weights, out = sys.argv[1:5]
conf_min = float(sys.argv[5])
H, W = int(sys.argv[6]), int(sys.argv[7])
os.environ["YOLO_AUTOINSTALL"] = "False"  # never let ultralytics pip-install a TFLite runtime into the venv
sys.path.insert(0, repo + "/scripts/eval")
sys.path.insert(0, repo + "/scripts/phone")
from types import SimpleNamespace

import teacher_cache as tc


def ultralytics_ok():
    try:
        import numpy as np
        model = tc._load_model(weights)
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        if "pedestrian" not in names:
            print("ultralytics: model names lack 'pedestrian':", names, file=sys.stderr)
            return False
        z = np.zeros((H, W, 3), np.uint8)  # synthetic frames, not dataset images
        res = model.predict([z, z], imgsz=[H, W], conf=conf_min, batch=tc.BATCH, verbose=False)
        return len(res) == 2
    except Exception as e:
        print("ultralytics cannot run the tflite:", repr(e)[:300], file=sys.stderr)
        return False


def run_replica():
    import types
    for pkg in ("adas_baselines", "adas_baselines.app"):  # load phone_yolo.py without the package __init__ files (they pull pipeline deps)
        m = types.ModuleType(pkg)
        m.__path__ = [os.path.join(repo, "src", *pkg.split("."))]
        sys.modules[pkg] = m
    import cv2
    import numpy as np
    import e5_phone_bench as eb
    from adas_baselines.app.phone_yolo import decode_and_nms
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    paths = tc.read_image_list(lst)
    params = {"mode": "images", "list": lst, "weights": weights, "weights_sha256": tc.sha256_file(weights), "imgsz": [H, W],
              "conf_min": conf_min, "backend": "pc_replica_tflite_cv2_letterbox", "max_boxes": eb.MAX_BOXES, "nms_iou": eb.IOU_NMS}
    prev = tc.load_resume(out, params, ["mode", "weights_sha256", "imgsz", "conf_min", "backend"])
    images = list(prev["images"]) if prev else []
    done = {im["path"] for im in images}
    todo = [p for p in dict.fromkeys(paths) if p not in done]
    it = Interpreter(model_path=weights, num_threads=4)
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    in_h, in_w = (int(v) for v in it.get_input_details()[0]["shape"][1:3])
    if (in_h, in_w) != (H, W):
        raise SystemExit(f"tflite input is {in_h}x{in_w}, expected {H}x{W}")
    new = 0
    for p in todo:
        bgr = cv2.imread(p)
        if bgr is None:
            raise SystemExit(f"cannot read image {p}")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w = rgb.shape[:2]
        meta = eb.letterbox_meta_rect(w, h, in_h, in_w)
        it.set_tensor(i_in, eb.letterbox_nhwc(rgb, meta, in_h, in_w))
        it.invoke()
        o = it.get_tensor(i_out)[0].copy()  # [14, N], boxes normalised by the input W/H
        o[[0, 2]] *= in_w
        o[[1, 3]] *= in_h
        dets = decode_and_nms(o, len(eb.BDD_NAMES), eb.BDD_NAMES, meta, conf_thresh=conf_min, iou_thresh=eb.IOU_NMS)
        dets = sorted(dets, key=lambda b: b.score, reverse=True)[:eb.MAX_BOXES]
        boxes = tc.boxes_to_records([[b.x1, b.y1, b.x2, b.y2] for b in dets], [b.score for b in dets],
                                    [b.class_id for b in dets], eb.BDD_NAMES, conf_min)
        images.append({"path": p, "w": int(w), "h": int(h), "boxes": boxes})
        new += 1
        if new % tc.SAVE_EVERY == 0:
            tc.write_json(out, {"params": params, "images": images})
    tc.write_json(out, {"params": params, "images": images})
    return {"mode": "images", "out": out, "listed": len(paths), "already_done": len(paths) - len(todo), "new": new,
            "images_total": len(images), "boxes_total": sum(len(im["boxes"]) for im in images)}


if ultralytics_ok():
    ns = SimpleNamespace(list=lst, weights=weights, out=out, imgsz=[H, W], conf_min=conf_min)
    summary = dict(tc.run_images(ns), backend="ultralytics")
else:
    summary = dict(run_replica(), backend="pc_replica_tflite_cv2_letterbox")
print(json.dumps(summary))
'@
[IO.File]::WriteAllText((Win Shim), ($shim -replace "`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
Invoke-Wsl "cd '$RepoW' && '$PhonePython' '$(Lin Shim)' '$RepoW' '$(Lin List)' '$PhoneTflite' '$(Lin Phone)' 0.001 544 960" "phone"

# ---- 4. teacher pseudo ground truth (conf >= PseudoConf)
if ($Force -or -not (Test-Path (Win Pseudo))) {
    Invoke-Wsl "cd '$RepoW' && '$Py' scripts/eval/bdd_val_list.py --pseudo-gt-from '$(Lin Teacher)' --min-conf $PseudoConf --out-gt '$(Lin Pseudo)'" "pseudo-gt"
} else { Write-Host "[pseudo-gt] exists, skipped" }

# ---- 5. three evaluations (images mode of phone_vs_teacher_object.py)
$evals = @(
    @{ Key = "TvG"; Pred = "Teacher"; Gt = "Gt" },
    @{ Key = "PvG"; Pred = "Phone"; Gt = "Gt" },
    @{ Key = "PvT"; Pred = "Phone"; Gt = "Pseudo" }
)
foreach ($e in $evals) {
    if ($Force -or -not (Test-Path (Win $e.Key))) {
        Invoke-Wsl "cd '$RepoW' && '$Py' scripts/eval/phone_vs_teacher_object.py --pred-json '$(Lin $e.Pred)' --gt-json '$(Lin $e.Gt)' --out '$(Lin $e.Key)'" ($names[$e.Key])
    } else { Write-Host "[$($names[$e.Key])] exists, skipped" }
}

if (-not (Test-Path (Win PvT))) { throw "missing $(Win PvT) after the run" }
Write-Host "done: $(Win PvT)"
