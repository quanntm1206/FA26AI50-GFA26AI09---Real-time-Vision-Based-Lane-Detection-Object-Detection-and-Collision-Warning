# RUN TODAY — C3: YOLOv10-N thêm 2 seed (máy bạn) — agent đọc hết rồi làm

## Việc cần làm
Train YOLOv10-N (Baseline 1 của phần Object) với **seed 29 và 43**, đúng recipe protocol (chỉ đổi seed), để báo cáo
mean ± std cho Baseline 1. Ước tính ~10 h/seed trên RTX 5060 Ti, tổng ~20 h. Máy Quân đang chạy song song phần khác.

## Trong gói này
| File | Vai trò |
|---|---|
| `C3_AGENT.md` | file này |
| `run_c3.ps1` | lệnh chạy duy nhất (Windows PowerShell 5.1/7) |
| `c3_baseline_seeds.py` | script train + val, tự resume từ `last.pt` |
| `protocol.json` + `protocol.json.sha256` | recipe đã khoá (copy của `object_rv2/common/protocol.json`), script kiểm sha trước khi chạy |

## Điều kiện (đã có từ lần train D4 fold B trên máy này)
1. Docker Desktop chạy, GPU dùng được trong Docker: `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi`.
2. Image D4 đã build: `docker images fa26ai71-d4` phải ra ít nhất 1 dòng (không cần build lại).
3. Thư mục work D4 (mặc định `D:\d4_work`) có `data\bdd100k_det_yolo\data_container.yaml` (dataset BDD100K đã giải nén
   từ lần D4).
4. Ổ chứa `<Work>\out_c3` trống ≥ 15 GB. Mạng ra github.com (Ultralytics tự tải `yolov10n.pt` chính thức lần đầu).

Thiếu điều kiện nào: dừng lại, báo người dùng đúng dòng FAIL; **hỏi người dùng trước khi cài/xây bất cứ thứ gì**.

## Chạy
1. Giải nén gói `run today.zip` vào một thư mục bất kỳ (ví dụ `D:\run_today`).
2. Mở **một cửa sổ PowerShell riêng** (để người dùng theo dõi), rồi:
```powershell
cd D:\run_today
Set-ExecutionPolicy -Scope Process Bypass
.\run_c3.ps1                      # nếu work dir D4 ở chỗ khác: .\run_c3.ps1 -Work E:\d4_work
```
3. Bị ngắt (mất điện, `CUDA error`, tắt máy): chạy lại **đúng lệnh đó**; script tự resume từ `last.pt` và bỏ qua seed
   đã xong. Lỗi lặp lại 3 lần: dừng và báo người dùng kèm 30 dòng cuối log.

## Luật (không được vi phạm)
- KHÔNG đổi hyperparameter, seed, `protocol.json`. Chỉ được thêm `--workers` thấp hơn nếu thiếu RAM. Hết VRAM: báo
  người dùng, không tự đổi batch.
- KHÔNG xoá run cũ, KHÔNG ghi đè `result_*.json`.
- KHÔNG báo "xong" khi chưa thấy dòng `C3 DONE` và 2 dòng `RESULT FILE ...` trong cửa sổ.

## Nộp kết quả
Upload lên Google Drive, thư mục `ADAS/results/m2_friend_c3/` (tạo nếu chưa có):
- `<Work>\out_c3\result_yolov10n_seed29.json`, `<Work>\out_c3\result_yolov10n_seed43.json`
- `<Work>\out_c3\runs\yolov10n_seed29\weights\best.pt`, `<Work>\out_c3\runs\yolov10n_seed43\weights\best.pt`
- `<Work>\out_c3\runs\yolov10n_seed*\results.csv`, `<Work>\logs\c3_*.log`

Rồi nhắn Quân 2 dòng `RESULT yolov10n_seed.. <mAP50-95>` in ở cuối log.
