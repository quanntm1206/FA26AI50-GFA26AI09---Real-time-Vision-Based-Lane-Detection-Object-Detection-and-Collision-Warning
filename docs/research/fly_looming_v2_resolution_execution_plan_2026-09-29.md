# Ke hoach giai quyet Fly-Looming V2 va chay nghiem thu

Ngay khoa ke hoach: 2026-09-29  
Pham vi: offline research; khong sua `TTC_METHODS`; khong mo sealed test.  
Tai lieu nen doc kem: `docs/research/fly_brain_adas_feasibility_2026-09-28.md`.

## 1. Muc tieu va trang thai hien tai

Muc tieu cua vong nay la dua V2 tu prototype co tin hieu sang mot qualitative looming cue co the nghiem thu an toan. V2 chi duoc goi la `qualitative_only` neu frozen validation dat tat ca gate; neu khong, ket luan la `reject`.

Bang chung hien tai:

- V1 la negative baseline va phai duoc giu nguyen.
- V2 confidence da co gia tri duong; normalized GF drive nang score cua mot sequence mau tu khoang `0.0029` len `0.56` ma khong thay doi V1.
- Dev smoke truoc lan sua operating-domain cuoi dat `5/18` approaching event, `0/8` false-warning control va lead trung binh `6.6` frame. Ket qua nay khong phai canonical vi config sau do da thay doi.
- Multiscale radius `6/3/1 px` khong tao them bang chung som cho cac vat the nam ngoai mien quan sat; khong dua multiscale vao mac dinh neu khong co bang chung moi.
- Hai blocker dang biet: evaluator chua dong bo hoan toan voi schema operating-domain moi; camera rotation/shake co the tao radial response lon hon approaching.

Research question:

> Co the loai bo translation/rotation do camera, on dinh cue theo thoi gian va dat 100% synthetic approaching recall ma van giu zero warning tren controls, runtime p95 <= 10 ms va toan bo safety invariant hien tai hay khong?

## 2. Nguyen tac khoa

1. Safety > research novelty > runtime.
2. Khong ha gate sau khi xem validation.
3. Dev duoc dung cho diagnosis, ablation va selection; validation chi chay dung mot lan tu frozen bundle.
4. Khong loai bo radial expansion chung do camera tien ve phia truoc: do co the chinh la collision signal. Ego-motion compensation chi uoc luong image-plane translation va rotation/shake.
5. Missing camera validity, ego path, track freshness hoac association phai `unknown`/`incomplete`.
6. Low looming khong duoc suppress B0 caution/warning.
7. B1 global la research cue, khong phai forward-collision warning khi thieu ego-path.
8. Moi lan chay dung `run_id` moi; khong ghi de artifact V1/V2 cu.
9. Khong them looming TTC vao `TTC_METHODS` trong vong nay.

## 3. Gia thuyet va thu tu uu tien

| Uu tien | Gia thuyet | Bang chung can de chap nhan |
|---|---|---|
| H1 | Full-scene rotation/shake dang bi dien giai thanh radial looming | Sau bu SE(2), rotation/shake response thap hon weakest approaching va khong phat cue |
| H2 | V2 GF score da dung scale nhung confidence/vote con thua va tre | `3/5` vote xuat hien truoc event onset tren moi approaching sequence |
| H3 | Corpus cu chua bao dam kha nang quan sat tai `200x150` | Moi sequence canonical thoa projected-width/onset operating domain da khoa |
| H4 | Dual-object dang bi danh gia thieu track | Slow/fast duoc score rieng tu mot motion field; fast object la event target |
| H5 | Real-data hien chua du evidence cho B2/B3 | Evaluator tra `incomplete`, khong noi suy B0/ego path/track state |

## 4. Phase R0 - Reproducibility va green baseline

Muc tieu: loai bo loi schema/test truoc khi thay doi thuat toan.

Cong viec:

- Dong bo evaluator voi `configs/depth/fly_looming_v2.yaml` cuoi cung: paired distance/speed/width, dual-object fast target, reversal frame va diagnostic aliases.
- Fix test con ky vong speed cu.
- Sinh dung 26 sequence/split voi stable IDs va hash deterministic.
- Xac minh V1 config SHA-256, V1 numerical replay va TTC contract khong doi.
- Ghi mot `baseline_snapshot.json` gom test count, source hashes, current failures va cac artifact V1/V2 lien quan.

Gate R0:

- Tat ca focused tests green.
- V1 replay nam trong tolerance da khoa.
- Khong co diff trong `src/adas_baselines/depth/ttc.py`.
- Cung config/seed sinh cung corpus hash tren hai lan chay.

Failure recovery:

- Neu schema core/config/evaluator lech nhau, dung ngay; sua contract test truoc khi sua implementation.
- Khong tiep tuc R1 voi test do.

## 5. Phase R1 - Ego-motion compensation an toan

Day la hard safety blocker va phai hoan tat truoc khi tune recall.

### 5.1 Mo hinh bu chuyen dong

Them V2-only background ego-motion estimator tren motion field low-resolution. Fit mo hinh SE(2) image plane:

```text
u(x,y) = tx - omega * (y - cy)
v(x,y) = ty + omega * (x - cx)
```

- Lay sample tu background/peripheral region; loai bbox track va ego-corridor trung tam khi co the.
- Fit bang robust iteratively reweighted least squares/Huber hoac trimmed least squares thuan NumPy.
- Chi tru `tx`, `ty`, `omega`; khong fit/tru radial expansion/divergence.
- Neu sample/inlier/rank khong dat gate, dat compensation `invalid` va cue can ego compensation phai abstain.
- B2 van dung interior minus annular surround sau compensation.
- B1 global dung center ROI voi peripheral surround; cam dung full-frame pseudo-bbox de tao forward warning.

Diagnostics bat buoc:

- `ego_translation_x`, `ego_translation_y`, `ego_rotation_rate`;
- `ego_motion_inlier_fraction`, `ego_motion_valid`;
- raw va compensated radial expansion;
- residual rotation score;
- ly do abstention.

### 5.2 Test R1

- Pure translation trai/phai/len/xuong.
- Rotation hai chieu va rotation + shake.
- Forward radial expansion khong bi xoa.
- Approaching object tren background dang xoay.
- Hai object + camera shake.
- Thieu background, textureless full frame va ill-conditioned fit phai fail closed.

Gate R1:

- Zero cue/warning tren tat ca rotation, shake, lateral va flicker controls.
- Maximum compensated control response < minimum approaching response trong declared domain.
- Approaching recall khong thap hon pre-compensation run.
- Runtime detector-only p95 <= 10 ms; incremental RSS <= 100 MB.

## 6. Phase R2 - Temporal evidence va event recall

Chi chay sau R1 pass.

### 6.1 Dong bo signal pipeline

- V2 GF drive giu cong thuc bounded `r / (r + emd_response_threshold)`; V1 dung raw residual nhu cu.
- Diagnostics giu ca `raw_residual_expansion` va `normalized_gf_drive`.
- Temporal confidence hold chi duoc duy tri khi:
  - GF accumulator con tren threshold;
  - khong co contraction/opposing evidence;
  - camera/track/ego-path con valid;
  - khong vuot max frame gap.
- `signed < 0`, track gap, camera invalid hoac association unstable phai reset/block positive vote.
- Khong cho cung mot frame append hai vote khi score nhieu region.

### 6.2 Dual-object va event semantics

- EMD chi tinh mot lan moi frame.
- Slow va fast bbox duoc score thanh hai track rieng.
- Fast track la target cho `event_onset_frame`; ca hai track van co raw diagnostics.
- Sequence detection dung cue hop le som nhat cua event target, khong dung cue cua slow object de tinh fast-object recall.

### 6.3 Micro-ablation dev-only

Chi neu canonical operating-domain van khong du pulse:

- `temporal_threshold`: `{0.5/255, 1/255, 2/255}`.
- `temporal_time_constant_seconds`: `{0.03, 0.05, 0.08}`.
- Moi ablation thay mot nhom bien; grid chinh khong doi cho toi khi micro-ablation duoc khoa.
- Khong them multiscale mac dinh neu recall/control/lead khong tang co y nghia.

Gate R2:

- Dev approaching recall `18/18` hoac tong so approaching duoc corpus canonical moi khai bao.
- Controls false warning `0`.
- Approach-then-recession khong co positive cue sau reversal.
- Tat ca successful warnings co lead >= 1 frame; median lead >= 3 frame.
- Post-warmup evaluable coverage = 100%.
- Persistence `2/5` chi research; fusion chi cho `>=3/5`.

Neu R2 khong pass, dung va ghi negative result; khong chay validation.

## 7. Phase R3 - Canonical dev screening va freeze

Chay exact V2 grid tren dev:

```text
radius:      0.04, 0.08, 0.12
GF decay:    0.15, 0.30, 0.60 s
persistence: 2, 3, 5
score:       0.08, 0.12, 0.18, 0.25, 0.35
confidence:  0.15, 0.30, 0.50
```

- Luu du 405 candidate, ke ca candidate fail.
- Candidate `2/5` khong duoc fusion.
- Selection: recall cao nhat duoi zero-control-warning cap -> lead tot hon -> p95 thap hon -> candidate ID de deterministic tie-break.
- Candidate recall 0 khong duoc freeze thanh usable.
- Freeze source/config/core/evaluator/corpus hashes, revision, protocol version va confidence model.
- Grid runner phai resume-safe: append mot record/candidate va skip candidate ID da hoan tat khi resume.

Gate R3:

- Selected dev candidate dat toan bo R1/R2 gates.
- `frozen_parameters.json.status = complete`.
- `selection_result = positive_candidate`.
- Khong co missing candidate hoac duplicate candidate ID.

## 8. Phase R4 - One-shot frozen validation

- Val chi doc frozen dev bundle; khong refit.
- Validator tu choi bundle sai hash/revision/protocol/corpus lineage.
- Danh dau lock file `validation_consumed.json` ngay khi bat dau de ngan chay lai vo tinh.
- Neu process bi crash truoc khi co metrics, cho phep resume cung run ID/checkpoint; khong cho run ID moi de tune.

Hard gate:

- 100% approaching sequence phat cue.
- Zero warnings tren receding, flicker, lateral, rotation/shake.
- Approach-then-recession safe sau reversal.
- Coverage sau warm-up 100%.
- Worst lead >= 1 frame; median lead >= 3 frame.
- Zero B0 warning suppression.
- Detector-only p95 <= 10 ms, RSS <= 100 MB, drift <= 10%.

Ket luan:

- Tat ca gate pass: `qualitative_only`.
- Bat ky gate fail: `reject`; khong tune lai bang val.

## 9. Phase R5 - Conditional real-data stress test

Chi chay neu R4 pass.

### Integration dev/val

- Chay B1 raw global cue tren toan bo anh.
- B1 thieu ego path phai `unknown` ve forward warning.
- Bao coverage, score/confidence distribution, temporal stability va frame-domain results.
- B2/B3 chi complete neu moi record co bbox, track ID, `fresh`, `association_stable`, `in_ego_path` va B0 warning.

### CCD validation

- Chay du 720 video validation; khong mo test.
- Dung `frame_labels` de tinh event recall, false alarms va lead time.
- Khong goi lead time la metric TTC.
- Sinh failure gallery tu actual FP/FN frame voi structured `failure_tags`.

F1B van `incomplete` neu khong co CARLA/timestamped metric TTC ground truth.

## 10. Man hinh terminal theo doi log

Co. Launcher mo dung mot cua so Windows Terminal chay distro Ubuntu WSL duoc phat hien tu `wsl.exe -l -q`; WSL chi chay `tail -n +1 -F` de hien thi log. Worker/evaluator van chay trong moi truong Windows da xac minh. Tracker an chi ghi bang chung window visibility, khong redraw/respawn; dong cua so log khong ket thuc worker.

Dev gate chi chap nhan Diagnose smoke hoan tat voi WSL window da duoc xac nhan; evidence nay co hieu luc toi da 24 gio va khong doi hoi terminal/process van con mo sau khi smoke ket thuc.

### 10.1 Scripts can tao

- `scripts/run_fly_looming_v2.ps1`: launcher va process manager.
- `scripts/run_fly_looming_v2_worker.ps1`: chay evaluator, ghi log/status/exit code.
- `scripts/watch_fly_looming_v2.ps1`: background visibility tracker cho cua so WSL, khong hien thi giao dien va khong so huu worker.

Interface:

```powershell
pwsh scripts/run_fly_looming_v2.ps1 `
  -Phase Dev `
  -RunId fly_looming_v2_dev_YYYYMMDD_HHMMSS `
  -OpenMonitor
```

Options:

- `-Phase Diagnose|Dev|Val|Integration|CCD`.
- `-RunId <id>` bat buoc.
- `-OpenMonitor` mac dinh true khi chay interactive.
- `-NoMonitor` cho CI/non-interactive.
- `-ResumeRun <artifact_dir>` resume candidate grid/interrupted evaluation.
- `-DryRun` in command, paths va gates nhung khong chay.

### 10.2 Process model

1. Launcher resolve `$RepoRoot` tu `$PSScriptRoot`; khong hardcode username/drive.
2. Worker chay bang `Start-Process ... -WindowStyle Hidden -PassThru`, ghi:
   - `logs/run.log` UTF-8;
   - `logs/stderr.log`;
   - `run_status.json` bang atomic replace;
   - `worker.pid`.
3. Launcher mo Windows Terminal visible bang `wt.exe` neu co; fallback sang visible `pwsh` window. May hien tai co `wt.exe` va PowerShell 7.
4. Monitor doc `run.log`, status va artifact counters; dong monitor khong kill worker.
5. Khong dung `Read-Host`, `pause` hoac prompt interactive.

Monitor hien thi:

```text
phase / run_id / protocol version
worker PID / elapsed time / exit code
candidate completed / total / current candidate
sequence completed / total
selected recall / false warnings / worst + median lead
p50 / p95 latency / RSS / drift
log freshness / last checkpoint / artifact directory
last 50 log lines
```

Heartbeat toi thieu:

- Moi candidate grid hoan tat, hoac toi da 30 giay.
- Moi 25 CCD video.
- Moi 500 Integration frame.

Safety cua launcher:

- Neu run directory da ton tai va khong co `-ResumeRun`, fail thay vi ghi de.
- `Val` yeu cau frozen bundle complete va confirmation token/lock noi bo; khong tu dong chay sau Dev.
- Monitor window la visible theo yeu cau nguoi dung; worker background dung hidden window.
- Ctrl+C trong monitor chi dong monitor. Lenh stop worker phai la mot command rieng, xac dinh PID va run ID.

Nguon PowerShell chinh thuc de implement: [Start-Process](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/start-process), [Get-Content](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/get-content), [Tee-Object](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.utility/tee-object).

## 11. Artifact va bao cao

Moi run tai `artifacts/depth/looming_v2/<run_id>/` phai co:

```text
config.json
data_manifest.json
candidate_results.jsonl
predictions.jsonl
metrics.json
diagnostic_distributions.json
ablations.json
runtime.json
failure_cases/
v1_v2_comparison.json
v1_v2_comparison.md
frozen_parameters.json          # dev only
validation_consumed.json        # val only
run_status.json
logs/run.log
logs/stderr.log
final_summary.json
```

`final_summary.json` phai tach:

- F0 circuit response;
- R1 ego-motion gate;
- R2 temporal/recall gate;
- F1A qualitative safety gate;
- detector-only runtime va full association runtime;
- F1B quantitative TTC = incomplete neu thieu GT;
- `status` va `conclusion` khong duoc suy dien tu artifact thieu.

## 12. Test va acceptance checklist

### Unit/contract

- V1 positional/numerical replay.
- SE(2) fit, outlier rejection, ill-conditioned abstention.
- Forward radial expansion preservation.
- V2 normalized drive bounds/monotonicity.
- Temporal hold/reset/recession behavior.
- Dual-track scoring tu mot motion field.
- Diagnostics immutable va schema-aligned.
- TTC methods/null/thresholds unchanged.

### Evaluator

- Exact 26-sequence corpus, deterministic hash.
- All candidate IDs unique; resume khong duplicate.
- Zero-recall candidate khong usable.
- Full controls va failure categories.
- Frozen provenance va one-shot validation lock.
- Test split rejection tren toan manifest truoc sampling.
- B1 khong fabricates ego path.
- B3 luon preserve B0 warning.

### Launcher/monitor

- Dry-run paths/commands dung voi Unicode workspace.
- Log window mo duoc qua `wt.exe` va fallback `pwsh`.
- Worker tiep tuc khi dong monitor.
- Status chuyen `running -> complete|failed|interrupted` va ghi exit code.
- Resume skip candidate da co hash hop le.

### Final gates

- `pwsh scripts/verify.ps1` pass.
- Focused depth/looming/TTC tests pass.
- `compileall` pass.
- `git diff --check` khong co loi moi.
- Independent review khong con Critical/Important.

## 13. Stop conditions

Agent phai dung, luu negative result va khong chay phase sau neu:

- Ego-motion compensation lam mat forward radial signal.
- Bat ky control nao tao warning.
- Dev recall < 100% sau cac ablation da khoa.
- Runtime/RSS/drift fail.
- Frozen hash/revision khong khop.
- Val da consumed va fail gate.
- Integration/CCD thieu evidence can thiet cho metric dang bao.

## 14. Nguon tham khao

1. Zhao et al., *A fly inspired solution to looming detection for collision avoidance*, iScience 2023: https://doi.org/10.1016/j.isci.2023.106337
2. Open full text cua EMD-LPLC2-GF paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10073940/
3. Klapoetke et al., *Ultra-selective looming detection from radial motion opponency*, Nature 2017: https://doi.org/10.1038/nature24626
4. Fu et al., *Harmonizing motion and contrast vision for robust looming detection*, Array 2023: https://doi.org/10.1016/j.array.2022.100272
5. *Towards Optical Flow Ego-motion Compensation for Moving Object Segmentation*, 2020: https://doi.org/10.5220/0010136301140120
6. OpenCV optical-flow tutorial: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
7. OpenCV feature matching/homography tutorial: https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
8. Research note noi bo: `docs/research/fly_brain_adas_feasibility_2026-09-28.md`

Ghi chu provenance: DOI/title metadata duoc doi chieu qua Crossref ngay 2026-09-29; iScience full text duoc kiem tra tren PubMed Central. Implementation phai clean-room; khong copy repository MATLAB khong khai bao license.
