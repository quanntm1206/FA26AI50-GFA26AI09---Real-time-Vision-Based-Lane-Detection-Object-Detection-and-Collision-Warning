# E5 — prompt cho máy train (có đủ BDD100K + CULane + A73)

Cách dùng: copy cả thư mục `handoff/` (gồm file này và `protocol_e5_small_models.json`) sang máy train. Mở Claude Code trong thư mục làm việc trên máy đó, rồi dán toàn bộ khối `text` bên dưới.

Protocol đã khoá tại commit `a96b0014313901a88bd0188039180b2b16ad58eb`, trong repo ADAS_Pipeline_v1. Mã SHA256 của file protocol (bản LF) là `4aa2a185ca93371639d238b7febb007b939b7bb4150009a747c81dfb3a4b2f7d`.

````text
You are running on a training machine that has the FA26AI71 datasets. Goal: train small
detector + lane models for the ADAS phone pipeline (Galaxy Tab S9 FE, Mali-G68 GPU) and
return weights + exports + logs. You do NOT evaluate on the phone; that happens later on
another machine. Report to the user in Vietnamese; code/commands in English.

## Rules
- Pre-registered protocol: protocol_e5_small_models.json next to this prompt (locked at
  ADAS_Pipeline_v1 commit a96b0014313901a88bd0188039180b2b16ad58eb, SHA256 of the LF file
  4aa2a185ca93371639d238b7febb007b939b7bb4150009a747c81dfb3a4b2f7d). Check the hash first
  (normalise CRLF -> LF before hashing). Do not change gates, seeds, epochs or data after
  seeing results. Any forced deviation (OOM, missing file) -> record in deviations.json
  with reason and the step where it happened.
- Never read .env*, tokens, credential files. No destructive actions (deleting datasets,
  git reset, overwriting existing runs/outputs) without asking the user.
- Do not upload anything; the user carries the zip.
- Long jobs: run in the background / a visible terminal with resume support; do not poll in
  a tight loop.
- Verify before claiming done: quote result.json lines and file SHA256.

## Step 0 — Preflight (report a table, stop if detector data is missing)
1. GPU (nvidia-smi), free disk (need >= 60 GB), OS, docker/WSL availability.
2. Locate datasets (search common roots such as D:\d4_work\data, ask the user if not found):
   - BDD100K det in YOLO format: images/{train,val}, labels/{train,val}, 69,863 train /
     10,000 val, 10 class names in this id order: pedestrian, rider, car, truck, bus,
     train, motorcycle, bicycle, traffic light, traffic sign. Confirm against
     PACK_MANIFEST.json if present.
   - RFS list bdd_rfs_names.txt (78,904 lines, 69,863 unique; e.g. d4_work\data\d4_pack).
     If absent: train without RFS and log deviation "no_rfs".
   - D1 weights yolov8s_best.pt (sha256 prefix f5d7772f) for the sanity check, if present.
   - A73 D4 pack (fold A / fold B human frames, pack index, a73_d4_pack.py) for run D-d.
   - CULane (train 88,880 / val 9,675 / test 34,680) and the reference CLRNet-R18 800x320
     checkpoint for Part L.
3. Environment: prefer the existing docker image fa26ai71-d4 (torch 2.11 cu128,
   ultralytics 8.4.171). Check `from ultralytics import YOLO; YOLO("yolo26n.pt")` loads.
   If YOLO26 is unsupported in that version, install a newer ultralytics in a NEW
   venv/image only (pin and record the exact version), never inside the old image, and use
   the same version for every run D-a..D-d.
4. Smoke: 1 epoch, fraction=0.01, for each detector model and 1 short iteration of Part L;
   each must finish and write its log.

## Part D — detector students
Recipe = D1 recipe; only the model, epochs and patience change (declared in the protocol):
  data: BDD yaml with all 10 names (keep the 10-way head so the app class map is
        unchanged), train restricted to classes [0,1,2,3,4,6,7]; train list = RFS list if
        present
  imgsz 960, epochs 30, batch 16, optimizer SGD, lr0 0.002, lrf 0.01, momentum 0.937,
  weight_decay 5e-4, warmup_epochs 3, patience 0 (no early stop), close_mosaic 10,
  mosaic 1.0, fliplr 0.5, scale 0.5, translate 0.1, hsv_h 0.015, hsv_s 0.7, hsv_v 0.4,
  erasing 0.4, auto_augment randaugment, amp True, deterministic True, val every epoch.
  If batch 16 OOMs, use batch 8 + nbs 64 and log the deviation (do not change lr).
Runs (in this order; resume from last.pt if interrupted):
  D-a  yolo26n.pt  seed 17, BDD only
  D-b  yolo11n.pt  seed 17, BDD only
  D-c  winner of {D-a, D-b} by BDD val 7-class mAP50 at imgsz 960 (.pt), seed 29, BDD only
  D-d  winner, seed 17, BDD + A73 human-labelled frames of ONE fold only (repeat x10, as
       in D4-7c; NO silver frames). The held-out fold is the 299-frame A73 set used for
       class accuracy (G2) — identify it from the D4 pack index / a73_d4_pack.py and train
       ONLY on the complementary fold. Before training, prove zero overlap with the
       held-out set by file name AND image SHA256, and that recording sessions are
       disjoint; write overlap_check.json (counts, session lists, verdict). If this cannot
       be proven, skip D-d and log why. Map A73 labels to the same 10-way ids (check the
       pack's class map and print the mapping).
For each run after training:
  1. val on BDD val, classes [0,1,2,3,4,6,7], imgsz 960, rect=True, conf 0.001, iou 0.7:
     save mAP50, mAP50-95 and per-class AP50 to result.json. Sanity (once, before D-a): D1
     yolov8s_best.pt under the same val call must give 7-class mAP50 0.6293 +/- 0.005,
     else stop and report.
  2. export ONNX (imgsz [544,960], opset 17, simplify) and TFLite fp16
     (format="tflite", half=True, imgsz [544,960]). For YOLO26 export BOTH end2end
     (default) and end2end=False if supported; record each output tensor name and shape.
  3. val the exported TFLite fp16 at 544x960 with the same settings — this is the G1
     number (>= 0.5673). Informational here; the binding check is redone elsewhere.
  4. record params, GFLOPs @960x544, train wall seconds, best/last epoch, and keep
     results.csv (epoch-by-epoch mAP50).

## Part L — lane (needs CULane)
Use Quân's pipeline: repo fa26_d4, script `Phân chia/Quân/scripts/train_official_lane.sh
--model clrnet` (WSL/Linux), upstream config clr_resnet18_culane.py.
  Anchor first: evaluate the reference CLRNet-R18 800x320 checkpoint on CULane VAL with
  the official eval; expect F1 0.799 +/- 0.01, else stop and report.
  L-a  CLRNet-R18 at img_w 640, img_h 256 (keep cut_height scaled to the same image
       fraction; keep everything else identical to the reference config), seed 17,
       15 epochs. Save the exact config diff.
  Evaluate on CULane VAL only (F1@IoU0.5, official eval). Gate G4: val F1 >= 0.779.
  Do NOT touch CULane test (it is opened once later, for the selected model only).
  Export ONNX with the same input/output layout as the deployed CLRNet ONNX (800x320
  version, sha256 prefix a6f17c53): same output tensor names/order, only H/W change; print
  both models' input/output names and shapes side by side.
  Record params, GFLOPs, wall time.
  Part L may run concurrently with Part D only if GPU memory clearly allows; otherwise run
  it after Part D.

## Deliverables
out/E5_<machine>_<date>/
  D-a/, D-b/, D-c/, D-d/ (+ overlap_check.json): best.pt, *.onnx, *_float16.tflite,
       args.yaml, results.csv, result.json
  L-a/: best.pth, *.onnx, config diff, val metrics json; anchor/: reference val metrics
  env.json (GPU, driver, torch, ultralytics, docker image id / venv freeze),
  deviations.json, SHA256SUMS (LF line endings)
Zip it, print the zip SHA256, and write a short Vietnamese report:
  - table of runs: model, seed, data, mAP50 (.pt / .tflite), mAP50-95, per-class AP50 for
    pedestrian and bicycle, GFLOPs, params, wall h, G1 pass/fail (informational)
  - lane: anchor F1, L-a val F1, G4 pass/fail
  - D-d overlap verdict
  - every deviation, and anything unexpected (export warnings, odd output shapes).
````
