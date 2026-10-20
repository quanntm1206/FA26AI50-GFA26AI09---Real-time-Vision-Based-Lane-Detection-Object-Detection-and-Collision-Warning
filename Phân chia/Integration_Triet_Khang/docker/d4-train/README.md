# D4 — gói train Docker (Drop 1)

D4 là đợt fine-tune detector, chia hai máy để chạy song song. Máy Quân (`m1_quan`, nhánh `object/d4-20261020-m1-quan-foldA`) train fold A. Máy bạn (`m2_friend`, nhánh `object/d4-20261020-m2-friend-foldB`) train fold B. Nhánh base `object/d4-20261020-base` không train. Mỗi máy có 6 job (`seed` 17 / 29 / 43, mask on / off) cộng một job smoke. Recipe khóa trong `jobs.json`: 12 epoch, lr0 0.002, imgsz 960, batch 16, patience 5, SGD, deterministic, `h_repeat` 10, `s_repeat` 2.

Drop 1 chỉ dựng máy và chứng minh train được bằng BDD (`bdd100k_det_yolo_v2`). Smoke: 1 epoch, 1% dữ liệu, parent `d1_rfs_best.pt`. Drop 2: `train_job` gọi `machine/exp/train_d4.py`, và `-Step setup` giải `d4_pack_blurred.zip` (kèm `.sha256.json`) vào `/data/d4_pack`. Phải chạy lại `-Step setup` trước `-Step run`. Mọi job fold vẫn `pending_data` cho đến khi pack được upload và status đổi thành `ready`.

Agent trên máy bạn đọc `AGENTS_D4.md` và chạy `run_jobs.ps1` (PowerShell 5.1 hoặc 7). Thư mục làm việc `D:\d4_work`: `in\`, `data\`, `out\`, `logs\`. Image `fa26ai71-d4:<12 ký tự đầu của git rev-parse HEAD>`, build từ repo root, không nhét data hay weight vào image:

```powershell
docker build --build-arg GIT_COMMIT=<sha> -f "Phân chia/Integration_Triet_Khang/docker/d4-train/Dockerfile" -t fa26ai71-d4:<short> .
```

File vào từ Drive `<DRIVE_LINK>`, thư mục `ADAS/jobs/d4_20261020/` (`d1_rfs_best.pt`, `inputs.sha256.json`, và Drop 2 `d4_pack_blurred.zip` kèm `.sha256.json`) và `ADAS/` gốc (`bdd100k_det_yolo_v2.zip` kèm `.sha256.json`), đặt trong `in\`.

Kết quả Drop 1: `out\smoke\smoke_result.json` và log smoke, upload lên Drive `ADAS/jobs/d4_20261020/results/m2_friend/`. Không commit weight, data, hay log có ảnh. Drop 2 upload thêm `out\results\<job>\` (result json, `best.pt`, `results.csv`, log) vào cùng folder đó.

## Chạy native trên máy Quân

Máy Quân (`m1_quan`) chạy native bằng `run_native.sh` trong WSL Ubuntu-E (venv `~/adas_object_work/.venv`, torch `2.11.0+cu128`, ultralytics `8.4.171`). Máy bạn (`m2_friend`) chạy Docker bằng `run_jobs.ps1`. So sánh luôn trong cùng fold nên khác stack giữa 2 máy không vào kết luận.

```bash
bash run_native.sh --machine m1_quan --pack <d4 pack> --bdd <bdd100k_det_yolo> --parent <d1 best.pt> --out <results> --step all
```

`--step preflight` kiểm tra pin, đĩa `--out` và SHA-256 của parent (tiền tố `f5d7772f`, digest đầy đủ lấy từ `jobs.json` hoặc manifest inputs nếu có). `--step run` chạy các job fold của máy này (bỏ `smoke_*`), bỏ qua job đã có `result.json`, thêm `--resume` khi đã có `weights/last.pt`.

