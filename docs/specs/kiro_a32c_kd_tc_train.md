# Kiro spec — amendment 32c: distillation phase 2 (temporal consistency)

Repo: E:\wt_app_test, folder object_rv2/e5. Create TWO new files only:
`object_rv2/e5/kd_tc_train.py` and `object_rv2/e5/tests/test_kd_tc_train.py`.
Do NOT modify kd_train.py, e5.py or any other file. Do not run training, do not commit.
Read `kd_train.py` and `tests/test_kd_train.py` first and follow their style (module docstring, typed helpers, same import of e5).

## What it does
Fine-tune the phase-1 student (D-d_kd best.pt) with the phase-1 loss (v8 loss + Localization Distillation, reuse
`kd_train.LDDetectionLoss` / `LDDetectionModel` / `load_teacher` / `LDLogger` / `check_plain_checkpoint`) PLUS a temporal-consistency
term TC on unlabeled consecutive frames:

    loss_box += LAM_T * TC
    TC = mean over chains and the 4 xyxy sides of SmoothL1(beta=1.0)( b_t - (b_{t-1} + b_{t+1}) / 2 , 0 )

b_* are the STUDENT's decoded boxes (xyxy, pixels of the 544x960 input) at fixed anchor indices, one chain = one object seen by the
teacher in 3 consecutive frames.

## Constants (module level)
```
TEACHER = kd_train.TEACHER
T, LAM = kd_train.T, kd_train.LAM            # 10.0, 0.25
LAM_T = 1.0
K_TRIPLETS = 2                                # triplets per training step
TC_CONF = 0.5; TC_NMS_IOU = 0.5; TC_CHAIN_IOU = 0.5; TC_MAX_CHAINS = 32   # per triplet, highest teacher score first
TC_FRAMES = "/mnt/e/week_runs/tc_094055"      # f_00001.jpg ... f_01600.jpg, 960x540, 10 Hz
TC_HW = (544, 960)
EPOCHS = 10
STUDENT_PARAMS = kd_train.STUDENT_PARAMS
OUT = Path("/mnt/e/week_runs/D-d_kdtc")
def student_path() -> str: return str(e5.out_root() / "D-d_kd/train/weights/best.pt")
```

## Pure helpers (unit-tested, CPU only)
1. `letterbox_544(img_bgr_960x540: np.ndarray) -> np.ndarray` : pad 2 px top and 2 px bottom with 114 -> (544, 960, 3); BGR->RGB;
   return float32 CHW in [0, 1]. Raise ValueError if the input is not (540, 960, 3).
2. `class TripletSampler(frames_dir, k, seed)`: lists f_*.jpg sorted; valid centres i in [1, n-2]; `sample() -> torch.Tensor`
   shape (3k, 3, 544, 960) ordered [prev0, mid0, next0, prev1, mid1, next1, ...] using `random.Random(seed)`; reads with cv2.
   Raise if fewer than 3 frames.
3. `teacher_dets(boxes_px, scores_logits, classes, conf, iou) -> list[tuple[Tensor xyxy (n,4), Tensor score (n,), Tensor anchor_idx (n,)]]`
   per image: score = sigmoid(scores_logits)[classes].max over those classes; keep score >= conf; `torchvision.ops.batched_nms` by class
   with iou; return kept boxes, scores and their ANCHOR INDICES (index into the anchor axis).
4. `chain_triplet(dets_prev, dets_mid, dets_next, iou_thr, max_chains) -> Tensor (m, 3) long` of anchor indices (prev, mid, next):
   for each mid detection, greedy one-to-one match (highest IoU first, IoU >= iou_thr) to prev and to next separately; keep mids
   matched on both sides; sort by mid teacher score desc; cap max_chains. Empty -> shape (0, 3).
5. `tc_term(b_prev, b_mid, b_next) -> Tensor` (each (m, 4) float): `F.smooth_l1_loss(b_mid - 0.5*(b_prev+b_next), zeros, beta=1.0)`
   (mean). If m == 0 return a zero that stays attached to the graph (pass any tensor with grad, e.g. `b_mid.sum()*0`).

## Box decoding
Use the criterion's own machinery: `make_anchors(feats, stride, 0.5)` from `ultralytics.utils.tal` and `self.bbox_decode(anchor_points,
pred_dist)` of v8DetectionLoss, then `* stride_tensor` -> xyxy pixels. Same decode for teacher and student (both reg_max 16, strides
8/16/32, same input size -> identical anchor axes; raise ValueError if anchor counts differ). Read "boxes", "scores", "feats" from
`parse_output(...)` exactly like `LDDetectionLoss.__call__` / `_teacher_boxes` (handle the `one2many` key the same way).

## Model / loss
- `TCDetectionLoss(kd_train.LDDetectionLoss)`: holds `sampler`, `lam_t`, `tc_last`, `chains_last`; method
  `tc_loss(model) -> Tensor`: imgs = sampler.sample().to(device, dtype of the student input);
  teacher forward under no_grad -> teacher_dets per image -> chain_triplet per triplet;
  student forward on the same imgs WITH grad but with every BatchNorm module of the student in eval mode during this forward
  (save each module's `training` flag, set eval, forward, restore) -> decode -> gather the 3 boxes per chain -> tc_term over the
  concatenated chains of all K triplets.
- `TCDetectionModel(kd_train.LDDetectionModel)`: `set_tc(sampler, lam_t)` stored with `object.__setattr__` (outside the module tree,
  like `_teacher_ref`); `init_criterion` returns TCDetectionLoss; override `loss(batch, preds=None)`:
  `total, items = super().loss(batch, preds)` (that is the LD loss times batch size), then `tc = self.criterion.tc_loss(self)`,
  add `lam_t * tc * batch_size` to total[0] (the box component, `total` is a 3-vector); return (total, items).
  Check how `BaseModel.loss` is written in the installed Ultralytics 8.4.171 before overriding and keep its contract.
- `__reduce_ex__`: like LDDetectionModel, also drop the TC attributes. Extend the train-only name tuple with
  `"_tc_sampler", "_tc_lam"` (define a module-level `_TRAIN_ONLY_TC = kd_train._TRAIN_ONLY + (...)`), so checkpoints stay a plain
  `DetectionModel`. `check_plain_checkpoint` must also reject `TCDetectionModel` / `TCDetectionLoss` / `_tc_sampler` strings
  (write a local `check_plain_checkpoint_tc` that calls kd_train's and adds those).
- `TCTrainer(kd_train.LDTrainer)`: `get_model` builds TCDetectionModel (same teacher checks as LDTrainer), then
  `set_tc(TripletSampler(TC_FRAMES, K_TRIPLETS, 17), LAM_T)`.
- `TCLogger(kd_train.LDLogger)`: also tc_last / per-epoch tc_mean and chains_mean into `tc_epochs.json`.

## Commands (`python kd_tc_train.py smoke|train|val`, WSL venv /home/admin_mugen/adas_exp/.venv)
- smoke: 1 epoch, fraction 0.01, val False, project OUT/"smoke"; print `SMOKE LD`, `SMOKE TC`, `SMOKE chains`, and the plain-YOLO param
  count of last.pt (must equal STUDENT_PARAMS), then `SMOKE OK`.
- train: as kd_train.train but rd = OUT, student = student_path(), trainer TCTrainer, same resume / CUDA OOM -> batch 8 logic,
  train_meta.json with method "Localization Distillation + temporal consistency, amendment 32c", T, LAM, LAM_T, K_TRIPLETS,
  TC_FRAMES, frame count, student sha256, teacher sha256, run_dir, batch_final, params, seed, wall time. Writes OUT/train.done.
- val: like kd_train.val, result.json in OUT with `baseline_D-d_kd_pt_mAP50` read from e5.out_root()/"D-d_kd/result.json".
OUT must be created with parents=True. Nothing is written under /mnt/d.

## Tests (`tests/test_kd_tc_train.py`, pytest, CPU, no GPU, no real weights, no real frames)
- letterbox_544 shape / padding value / range; ValueError on wrong size.
- TripletSampler on a tmp dir with 5 tiny 960x540 jpgs: shape (6,3,544,960), triplets are consecutive, deterministic for a seed.
- tc_term: exactly 0 for linear motion (b_prev=x, b_mid=x+d, b_next=x+2d); known value for a 2 px bump (smooth_l1 beta 1 -> 1.5);
  zero but has grad_fn for m = 0.
- chain_triplet: a moving object matched across 3 frames -> 1 chain with the right anchor indices; an object missing in next -> 0
  chains; one-to-one (two mids cannot take the same prev); cap.
- teacher_dets: conf filter, class subset, NMS keeps the higher score, anchor indices returned.
- reduce: a TCDetectionModel built from a tiny yaml (see how tests/test_kd_train.py builds models) deep-copies / pickles to a plain
  DetectionModel without `_tc_sampler`.

Reply with the list of functions created and how you checked the Ultralytics 8.4.171 API (file + line).
