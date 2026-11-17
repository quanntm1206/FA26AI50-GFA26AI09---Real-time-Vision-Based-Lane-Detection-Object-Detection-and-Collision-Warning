# Phone models vs PC teachers (fidelity and error split)

Report targets: IV.4.6 (phone models), VI.1.7 (error analysis). Also V.1.1 (models per deployment).

Evidence files in this folder:

- `phone_vs_teacher_v1.json`: the registered protocol (copy of `E:/wt_eval/docs/reports/app/phone_vs_teacher_v1.json`), registered 2026-11-14 before any number was computed.
- `phone_vs_teacher_v1_report.json`: results (**not copied yet**; source `E:/wt_eval/docs/reports/app/phone_vs_teacher_v1_report.json`). Abbreviated below as `report.json`.
- `phone_vs_pc_models.json`: PC vs phone model table (**not copied yet**; source `E:/wt_eval/docs/reports/app/phone_vs_pc_models.json`). Abbreviated below as `models.json`.
- `phone_vs_teacher_v1.png`, `phone_vs_pc_models.png`: charts (**not copied yet**; same folder as the JSON sources).

See "Pending copies" in `README.md`. Every number below is cited as `file -> key path`.

## Read this first: what the A73 numbers mean

The A73 clip has no labels. Every A73 number below is **fidelity to a teacher** (agreement with a larger PC model), not accuracy.
This is stated in the protocol (`phone_vs_teacher_v1.json -> caveat`) and must stay in the report text.

The protocol also says fidelity counts as a result only if it tracks accuracy on a labelled set (Spearman rho >= 0.5 between per-segment fidelity and per-segment accuracy).
It does not, where it could be computed:

- Object: rho = 0.0835 over 50 chunks of 200 BDD val images (`report.json -> fidelity_validity.object`). Verdict "descriptive only (rho < 0.5)".
- Lane: not computable. `lane_layer_a.json` does not exist and there is no per-image student F1 (`fidelity_validity.lane.reason`).
- Range: not computable. The per-sequence AbsRel script failed with `ModuleNotFoundError: No module named 'pandas'` (`fidelity_validity.range.reason`).

So all fidelity numbers are descriptive. The report must not use them as gates or as accuracy claims. The lane and range gate rows are marked
"validity not confirmed" in `report.json -> gates`.

## Models compared

| Part | PC teacher | Phone model (F13 build) | Source |
|---|---|---|---|
| Object | D1, YOLOv8s fine-tuned at 960, 7 classes | yolo11n D-b, 544x960 fp16 TFLite on the LiteRT GPU delegate | `phone_vs_teacher_v1.json -> teachers, phone_models`; `models.json -> rows` |
| Lane | CLRNet-R18 ONNX | UFLDv2 student, QDQ (u16 activations, u8 per-channel weights) on the Hexagon HTP | same |
| Range | FUc (geometry, fused height prior and ground plane) | `range=app` (class height prior); V2-M opt-in | same |

Size and speed (`models.json -> rows[*]`, `comparisons`):

| Row | Parameters | GFLOPs | File size MB | Phone latency p50 / p95 ms |
|---|---|---|---|---|
| D1 YOLOv8s (PC) | 11,139,470 | 64.49 at 960x960 | 22.54 | n/a |
| yolo11n D-b (phone) | 2,591,790 | 8.30 at 544x960 | 5.40 | 63.75 / 71.73 (n = 23,441 frames, 3 F13 runs, `det_ms`) |
| CLRNet-R18 (PC) | 11,789,966 | not measured | 47.39 | n/a |
| UFLDv2 student QDQ (phone) | 27,409,064 (see note) | not measured | 27.92 | 23.11 / 25.27 (n = 45,709 results, `lane_infer_ms`) |

- Ratios PC / phone for the detector: parameters 4.30, GFLOPs 7.77, file size 4.17 (`comparisons[object]`).
- Parameter note for the student: the count is the sum of initializer elements of the QDQ graph. It includes quantization scales and zero points, and does not count weights stored as Constant nodes
  (`rows[lane_ufldv2_student_htp].complexity_extra.note`). Do not write "the student has more parameters than CLRNet" in the report. The two counts are not comparable.
- PC latency was not measured (`latency_pc` is null with reason "run with --measure-pc"). Do not quote a PC / phone latency ratio.
- Range models have no learned weights (geometric code), so parameters and GFLOPs are 0.
- **Open item:** the TFLite file on disk has sha256 `a476d2fb...eae1`, while the registry expects `24538cf7...9006`, which is the detector hash recorded in every A73 run (`models.json -> rows[object_e5_db_phone].file.sha256_matches_expected` is false; `report.json -> layer_b.detectors`).
  The runs and the file on disk are therefore not proven to be the same TFLite file. Resolve this before the report quotes a hash for the phone detector.

## Layer A: labelled sets (accuracy and fidelity)

### Object, BDD100K val, 10,000 images, 7 classes (`report.json -> layer_a.object`)

| Quantity | mAP50 | 95% CI |
|---|---|---|
| Teacher vs GT (accuracy) | 0.6073 | 0.5943 - 0.6220 |
| Phone replica vs GT (accuracy) | 0.5629 | 0.5498 - 0.5777 |
| Phone replica vs teacher pseudo-GT, conf >= 0.5 (fidelity) | 0.8592 | 0.8468 - 0.8728 |

- Capacity gap: teacher minus phone = 0.0444 (`error_split.object.components.capacity`). `models.json -> comparisons[object].accuracy_delta`: -4.4 points, CI -6.4 to -2.5 (conservative CI built from the two source CIs).
- The teacher's mAP50 here (0.6073) is lower than the 0.6303 in the protocol (`teachers.object.labeled`, from `d1_sanity.json`). The two come from different scorers. Quote one source per sentence and name it.
- Precision and recall vs GT (`layer_a.object.teacher_vs_gt`, `phone_vs_gt`): teacher P 0.825 / R 0.714; phone P 0.852 / R 0.657.
- Recall by box height vs GT (`height_recall`): teacher 0.546 (< 32 px), 0.803 (32-96 px), 0.933 (> 96 px); phone 0.445, 0.769, 0.929.
  The phone loses most on small boxes (-0.101 below 32 px) and almost nothing on large ones (-0.003 above 96 px).
- AP50 per class vs GT (teacher / phone): pedestrian 0.690 / 0.638, rider 0.487 / 0.445, car 0.827 / 0.797, truck 0.619 / 0.574, bus 0.613 / 0.560, motorcycle 0.480 / 0.444, bicycle 0.537 / 0.482.
  The phone is lower in every class.
- Fidelity per class (`phone_vs_teacher.AP50`): car 0.973, pedestrian 0.912, truck 0.862, bus 0.859, rider 0.853, bicycle 0.795, motorcycle 0.761.

### Lane

CULane VAL student-vs-teacher score: **not measured** (`report.json -> layer_a.lane`, file `lane_layer_a.json` not found).
Only the earlier figure is available: the CLRNet teacher scores CULane test F1 79.14 +- 0.23 over 3 seeds (`phone_vs_teacher_v1.json -> teachers.lane.labeled`).
Student F1 on CULane VAL: 0.7687 for the float16 GPU build (`app_fps_protocol_v1.json -> gates.lane_G2prime.applies_to`, file `app_val_fp16.json`) and 0.7685 for the QDQ u16 per-channel build
(`amendment_1c.spike_7_qnn_htp.val_f1_ort_cpu.u16_pc` 0.768517, measured with ORT on the CPU, not on the HTP). These are F1 against labels on VAL, not agreement with the teacher, and VAL and test are not the same set. Do not put them in one row with 79.14.

### Range, KITTI Tracking replay, 16 sequences (`report.json -> layer_a.range`)

| Estimator | AbsRel vs GT (95% CI) | AbsRel vs FUc (95% CI) |
|---|---|---|
| FUc (teacher) | 0.0792 (0.0691 - 0.0941) | 0 by definition |
| V2-M | 0.0896 (0.0806 - 0.1011) | 0.0303 (0.0254 - 0.0348) |
| app (default) | 0.0997 (0.0878 - 0.1112) | 0.0499 (0.0463 - 0.0527) |

- Capacity gap: app minus FUc vs GT = 0.0206 (`error_split.range.components.capacity`). `models.json` gives CI +0.3 to +3.8 points (conservative).
- App AbsRel vs FUc by distance bin (m): 0-15 0.0667, 15-30 0.0540, 30-50 0.0411, > 50 0.0406. App AbsRel vs GT in the > 50 m bin is 0.2101 (n = 273 boxes).
  The > 50 m GT bin is small. Do not draw a distance conclusion from it without saying so.
- Range gate (`gates.range`): V2-M on KITTI passes (0.0303 <= 0.0549 = 1.10 x 0.0499). On A73 it is "not evaluable" because no matched box has a valid V2-M range in the phone column.
  This is a data gap, not a model result.

## Layer B: the A73 clip (fidelity only)

Same four lane variants as in `app_fps.md`. All 12 runs use the same detector hash `24538cf7...9006` (`report.json -> layer_b.detectors`),
so differences between variants in object fidelity are run-to-run variation, not model differences.

| Variant | Object mAP50 vs teacher (mean of 3 runs) | Lane agree rate vs CLRNet (PC) | Range AbsRel vs FUc (app range) |
|---|---|---|---|
| F0L (CLRNet RFS through the app) | 0.4816 | 0.8293 | 0.1017 |
| F12L | 0.4586 | 0.8556 | 0.1012 |
| F12S | 0.4577 | 0.8574 | 0.0998 |
| F13 | 0.4201 | 0.8435 | 0.0999 |
| All 12 runs | 0.4545 | 0.8464 | 0.1006 |

Keys: `layer_b.variants.<v>.object_map50.value`, `.lane_agree.value`, `.range_app.value`; `layer_b.all_runs`.

- Object fidelity per run varies from 0.375 (F0L r1) to 0.592 (F0L r2). Per-run CIs are wide (for example F13 r3: 0.333 - 0.617). The variant CIs in the JSON are means of per-run bounds, not pooled CIs (`ci_note`).
  Do not rank the variants on object fidelity.
- Object precision and recall on A73 (all runs): P 0.640, R 0.847 (`layer_b.all_runs`).
- F0L per class (`breakdown.object_class`): car AP50 0.807 (about 908 teacher boxes per run), truck 0.782 (about 483). The other classes have too few boxes (pedestrian about 3.7, rider 1, bus 24, motorcycle 25, bicycle 0 per run).
  Only car and truck are usable. The protocol rule `min_cell_n` is 30.
- F0L recall by box height (`breakdown.object_height`): 0.791 (< 32 px), 0.758 (32-96 px), 0.927 (> 96 px).
- Lane agree: F0L is the ceiling at 0.8293. The three student variants are 0.84 - 0.86. All three pass the "ceiling - 0.05" lane gate (`gates.lane.overall`), with the "validity not confirmed" flag.
  The students are not worse than CLRNet running through the app. The shortfall from perfect agreement exists for CLRNet too.
- Range on A73: AbsRel vs FUc about 0.10 for the app range in every variant, versus 0.0499 on KITTI. The V2-M range is not measured on A73 (see above).

## Error split (`report.json -> error_split`)

Rule (`phone_vs_teacher_v1.json -> error_split.fine_tune_rule`): the largest gap names the action.

| Part | Capacity | Quantization / runtime | A73 domain | Class or distance | Largest | Action named by the rule |
|---|---|---|---|---|---|---|
| Object (mAP50) | 0.0444 | 0.0032 | 0.3775 | 0.0984 (worst class: motorcycle) | A73 domain | fine-tune on A73 with teacher pseudo-labels plus a small hand-reviewed set |
| Lane (agree rate) | not measured | 0.1707 | not measured | not measured | quantization / runtime | fp16 / QAT |
| Range (AbsRel) | 0.0206 | 0.0 | 0.0517 | 0.0168 (worst bin 0-15 m) | A73 domain | fine-tune on A73 |

How each cell is built (`components.<name>.how`):

- Object, quantization / runtime: worst absolute mAP50 difference between the phone and the PC replica on the BDD val330 parity set, 0.0032 (GPU delegate), 0.0016 (CPU), from `group_d_v1.json`.
- Object, A73 domain: BDD fidelity 0.8592 minus A73 fidelity 0.4816 (F0L mean). The sign is negative: A73 is lower (`signed_a73_minus_labeled` -0.3775).
- Lane, quantization / runtime: 1 minus the F0L agree rate. It is the loss of CLRNet going through the app. It is not a student-specific loss. The lane G1 parity on CULane val330 is 0.9933 for CLRNet RFS and 0.9033 for the student (strict rule) (`how` field, from `group_d_v1.json`).
- Range, quantization / runtime: 0.0, largest relative difference phone vs PC replica over 80 parity runs, tolerance 0.001 (`depth_ttc_parity_v1.json`).
- Range, A73 domain: app range vs FUc on A73 (F0L mean) minus on KITTI.

Cautions to write next to this table:

1. The cells mix different metrics (mAP50, agree rate, AbsRel) and, within one part, two different pseudo-labelled sets. A "largest gap" is a pointer for what to try, not a measured cause.
2. The A73 domain gap for the object part compares fidelity on BDD with fidelity on A73. The object fidelity has rho 0.08 against accuracy, so the 0.3775 is descriptive. The report should say "large gap, cause not separated".
3. The lane row names "fp16 / QAT" only because the other lane cells are not measured. It should not be read as a finding that quantization is the lane problem.
4. Gates for object: `gates.object.overall` is empty. No candidate detector exists yet on A73 (all runs use D-b), so the object gate is "not evaluable".

## Suggested paragraphs for IV.4.6 (phone models)

Paragraph 1.
The phone uses three components. The detector is a YOLO11n model (D-b) at 544x960 in fp16, running on the GPU through LiteRT. It has 2.59 million parameters and 8.3 GFLOPs.
The PC teacher is a YOLOv8s model at 960 with 11.1 million parameters and 64.5 GFLOPs, so the phone model is 4.3 times smaller in parameters and 7.8 times smaller in compute.
The detector takes 63.7 ms per frame at the median (71.7 ms at the 95th percentile) on the A73 over three F13 runs.

Paragraph 2.
The lane model is a UFLDv2 student, quantized to u16 activations and u8 per-channel weights, running on the Hexagon HTP. Its median inference time is 23.1 ms (95th percentile 25.3 ms).
The PC teacher is CLRNet-R18. We do not compare parameter counts of the two lane models, because the quantized graph count includes scale and zero-point tensors.
The range part uses geometry (a class height prior) and has no learned weights.

Paragraph 3.
On 10,000 BDD100K validation images the phone detector reaches mAP50 0.563 (95% CI 0.550 - 0.578) against 0.607 (0.594 - 0.622) for the teacher.
The 4.4-point gap comes mostly from small objects: recall on boxes below 32 px is 0.445 for the phone and 0.546 for the teacher, and on boxes above 96 px it is 0.929 and 0.933.

## Suggested paragraphs for VI.1.7 (error analysis)

Paragraph 1 (method and caveat).
We split the error of each phone component into four parts: capacity (phone vs teacher, both against labels), quantization and runtime (phone vs its PC replica), domain (the A73 clip vs a labelled set), and per-class or per-distance gaps.
The A73 clip has no labels, so all A73 numbers measure agreement with the teacher, not accuracy. On BDD val this agreement did not follow accuracy across 50 chunks of 200 images (Spearman rho 0.08), so we report it as descriptive.

Paragraph 2 (object).
The capacity gap is 0.044 mAP50, the quantization and runtime gap is at most 0.003, and the per-class gap (worst class: motorcycle, fidelity 0.761 against 0.859 overall) is 0.098.
On the A73 clip the agreement of the phone detector with the teacher is 0.48 mAP50, against 0.86 on BDD val. This is the largest gap, 0.38. We cannot say how much of it comes from the domain and how much from the lower quality of teacher pseudo-labels on the clip.
Only cars and trucks have enough boxes on the clip to report per-class values (AP50 0.81 and 0.78).

Paragraph 3 (lane).
The CLRNet model running through the app agrees with its PC copy on 83% of lane results on the A73 clip. The student variants agree on 84% to 86%. So a loss of about 15 points against a perfect match is a property of the app path and the scoring rule, not of the student alone.
We could not measure the lane capacity and domain gaps, because the CULane VAL student-vs-teacher file was not produced.

Paragraph 4 (range).
Against labels on KITTI Tracking the default range estimator has AbsRel 0.100, and the FUc teacher has 0.079. On the A73 clip the default estimator differs from FUc by AbsRel 0.10, against 0.05 on KITTI.
The V2-M estimator could not be scored on the A73 clip, because no matched box had a valid range in the phone log.

Paragraph 5 (what it means for fine-tuning).
By the rule fixed before the measurement, the largest measured gaps for the object and range parts are domain gaps, so the proposed action is to fine-tune on A73 data with teacher pseudo-labels and a small hand-reviewed set.
`a73_adapt.md` describes this experiment. Its results are pending.

## Not measured (do not fill with estimates)

From `report.json -> not_measured`: student-vs-teacher lane score on CULane VAL; lane capacity, domain and class terms; V2-M range on the A73 clip (all 12 runs);
V2-M per-distance A73 bins; bicycle AP50 on A73 (no bicycle boxes); PC latency of every model. From `models.json -> not_measured`: GFLOPs of both lane models, per-estimator range latency.
