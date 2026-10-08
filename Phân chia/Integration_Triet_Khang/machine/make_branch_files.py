"""Write the branch-specific files for one machine branch (run from the repo root, on that branch):

  python "Phân chia/Integration_Triet_Khang/machine/make_branch_files.py" --machine machine_2_medium

Writes: <repo>/AGENTS.md (read automatically by Codex, Copilot, Cursor, ... and Claude Code >= 2.1.277),
        <repo>/CLAUDE.md (one line: @AGENTS.md, for Claude Code versions that only read CLAUDE.md),
        Phân chia/Integration_Triet_Khang/machine/THIS_MACHINE.json (the runner picks the models from it).
`--machine none` writes the base-branch version (no machine).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
PKG_REL = "Phân chia/Integration_Triet_Khang"
ASSIGN = json.loads((PKG / "protocol" / "machine_assignment_v1.json").read_text(encoding="utf-8"))["machines"]
BRANCHES = {"machine_1_light": "object/machine-1-light-yolov10s", "machine_2_medium": "object/machine-2-medium-yolo11s",
            "machine_3_heavy": "object/machine-3-heavy-yolov8s"}
BASE_BRANCH = "object/machines-light-medium-heavy-20261003"

COMMON_RULES = f"""## Luật bắt buộc (không được vi phạm)
- Không sửa `src/adas_baselines/contracts.py`, `pipeline.py`, class order, evaluator, `{PKG_REL}/protocol/*.json`, `{PKG_REL}/contracts/*`. Cần đổi thì báo Quân.
- Không đổi hyperparameter. Chỉ được override `batch` khi OOM (runner tự ghi lại) và `workers`.
- Không dùng BDD100K test hoặc sealed integration test. Không ghi đè `result_*.json` đã xong. Không xoá run cũ.
- Chạy lại đúng lệnh cũ nếu bị ngắt: runner tự resume từ `last.pt`.
- Không bao giờ báo "xong" khi gate chưa chạy. Phải dán dòng `OVERALL ...` của gate report vào báo cáo.
- Dataset zip (vài GB) **không có trong git**: phải copy `*.zip` **kèm** `*.zip.sha256.json` vào máy.
- Không commit dataset, `.venv`, `best.pt`, thư mục `adas_object_work` vào git.
"""


PREREQ = f"""## 0. Điều kiện máy — kiểm bằng preflight trước khi làm gì khác
Chạy: `python "{PKG_REL}/machine/preflight.py" --work-dir ~/adas_object_work --det-zip <bdd100k_det_yolo_v2.zip> [--seg-zip <...>] [--kitti <...>]`
(runner cũng tự chạy bước này). Mỗi dòng FAIL có hướng dẫn sửa. **Hỏi người dùng trước khi cài phần mềm hệ thống** (driver, Python, Git).

| Thành phần | Yêu cầu | Cài thế nào |
|---|---|---|
| GPU | NVIDIA, VRAM ≥ 8 GB | — |
| Driver NVIDIA | ≥ 570.65 (Windows) / ≥ 570.26 (Linux) — tối thiểu cho CUDA 12.8 theo NVIDIA CUDA release notes | nvidia.com/drivers, khởi động lại máy |
| Python | **3.11** (đúng 3.11; venv do runner tạo) | Windows: `winget install -e --id Python.Python.3.11` · Ubuntu: `sudo apt install python3.11 python3.11-venv` (không có thì deadsnakes PPA / pyenv) |
| Git | bất kỳ | Windows: `winget install -e --id Git.Git` · Ubuntu: `sudo apt install git` |
| Ổ đĩa trống tại work dir | yếu ≥ 30 GB · vừa ≥ 36 GB · mạnh ≥ 40 GB | work dir mặc định `~/adas_object_work` (ngoài repo, tránh lỗi đường dẫn dài Windows) |
| Mạng | pypi.org, download.pytorch.org, github.com (Ultralytics tải weight COCO chính thức lần đầu) | — |
| PowerShell (Windows) | cho phép chạy script | `Set-ExecutionPolicy -Scope Process Bypass` (chỉ phiên hiện tại) |

**Package Python** (runner tự cài vào venv, KHÔNG cài tay, KHÔNG đổi version) — nguồn: `{PKG_REL}/env/requirements-integration.txt`:
`torch==2.11.0` + `torchvision==0.26.0` (index `https://download.pytorch.org/whl/cu128`), `ultralytics==8.4.171`, `onnx>=1.16`,
`onnxruntime-gpu[cuda,cudnn]>=1.30`, `transformers>=4.56`, `numpy>=1.26`, `opencv-python>=4.8`, `pillow>=10`, `pandas>=2.0`,
`matplotlib>=3.8`, `pyyaml>=6`, `pytest>=8`, `scipy>=1.11`. Môi trường đạt khi `gates/gate_env.py` in `ENV PASS`.
Lỗi `import torch` báo thiếu DLL trên Windows → cài "Microsoft Visual C++ Redistributable" (x64) rồi chạy lại.

**Data ở đâu (máy Quân hay Google Drive folder `ADAS`)**: đọc `DATA_LOCATIONS.md` — local `E:\\Đồ án\\data\\DATA_LOCATIONS.md`, bản sao trên Drive `ADAS/DATA_LOCATIONS.md` (https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB). Sau mỗi lần upload / tải data về / xoá bản local trên máy Quân: chạy `python "E:\\Đồ án\\data\\tools\\update_data_locations.py"`.
**Dữ liệu (không có trong git, copy tay, luôn kèm file `.sha256.json`):**
- `bdd100k_det_yolo_v2.zip` (~4.7 GB) + `bdd100k_det_yolo_v2.zip.sha256.json` — mọi máy. **KHÔNG dùng `bdd100k_det_yolo_v1.zip`**: v1 không có box pedestrian/motorcycle/bicycle (registry ghi INVALID, `setup_pack.py` từ chối, gate DET-01 FAIL mọi kết quả train trên v1). Đã train trên v1 → đổi tên thư mục work cũ (không xoá) rồi chạy lại.
- `bdd100k_insseg_yolo_v1.zip` + `.sha256.json` — máy vừa/mạnh, 1.06 GB, đã build 2026-10-03 (sha `a9e75056…62bf`, mask dẫn xuất từ semantic map chính thức) (`{PKG_REL}/dataset/BDD100K_INSSEG.md`).
- `car_type_cls_v2.zip` + `truck_type_cls_v2.zip` (+ `.sha256.json`) — máy yếu (2 classifier loại xe, VTC-01; `{PKG_REL}/dataset/VEHICLE_TYPE.md`). `vehicle_type_cls_v1.zip` đã bị thay (học theo miền ảnh). Chưa có pack → runner bỏ qua classifier, VTC-01 = PENDING.
- KITTI Tracking (`00_SHARED_INTEGRATION.zip` → `canonical/KITTI/Tracking`, chỉ cần `training/`) — máy mạnh.
"""


def agents_md(machine: str | None) -> str:
    if machine is None:
        rows = "\n".join(f"| `{BRANCHES[m]}` | {ASSIGN[m]['tier']} | {', '.join(ASSIGN[m]['train'])} |" for m in BRANCHES)
        return f"""# AGENTS.md — nhánh gốc phần Object ({BASE_BRANCH})

Nhánh này chứa code + gate dùng chung, **không** train model nào (`{PKG_REL}/machine/THIS_MACHINE.json` có `machine: null`).
Mỗi máy phải checkout **đúng nhánh của máy đó**:

| Nhánh | Máy | Train |
|---|---|---|
{rows}

Việc của agent trên nhánh này: chỉ sửa code/tài liệu dùng chung nếu người dùng yêu cầu, chạy `python -m pytest -q "{PKG_REL}/gates/tests"`, không chạy train.
Sửa code dùng chung: commit ở nhánh này rồi **merge** sang 3 nhánh máy (không force-push), chạy lại `machine/make_branch_files.py` trên từng nhánh máy.
Đọc trước: `{PKG_REL}/README.md`, `{PKG_REL}/REQUIREMENTS.md`.

## Máy đo chung (RTX 4060 laptop) — chạy từ nhánh này
1. `run_machine.ps1 -SetupOnly -DetZip <bdd100k_det_yolo_v2.zip> -Author <tên>` (Linux: `run_machine.sh --setup-only --det-zip ... --author ...`) → venv + `ENV PASS` + giải nén dataset.
2. Gom 5 checkpoint: mỗi model một `result_<model>_seed17.json` và `best.pt` đặt tại `<dir>/runs/<model>_seed17/weights/best.pt`.
3. Latency (RT-01): `<venv python> object_rv2/common/benchmark_latency.py --results <dir> --data ~/adas_object_work/datasets/bdd100k_det_yolo/data.yaml --out latency.json` → đặt vào bài nộp Triết `latency/latency.json`.
4. Chạy song song (INT-01/02): `object_rv2/parallel_pipeline/parallel_runner.py` cấu hình D (`--every depth_da2_small=3`), cần object backend xuất `track_frame_v1` và fusion của Khang.

{PREREQ}
{COMMON_RULES}"""
    a = ASSIGN[machine]
    models = a["train"]
    seg = [m for m in models if m.endswith("-seg")]
    heavy = machine == "machine_3_heavy"
    vt = any("-cls-" in m for m in models)
    seg_step = (f"""4. Model seg ({', '.join(seg)}) cần pack `bdd100k_insseg_yolo_v1.zip`. Không có pack trên máy → runner tự bỏ qua seg, SEG-01/02 = PENDING; xin người dùng file zip, **không** tự tạo dữ liệu seg thay thế.""" if seg else
                "4. Máy này không train segmentation (YOLOv10 không có bản `-seg` chính thức).")
    return f"""# AGENTS.md — máy {a['tier']} · `{machine}` · nhánh `{BRANCHES[machine]}`

**Nhiệm vụ của nhánh này:** train và nộp đúng các model **{', '.join(models)}** của phần Object (dự án ADAS FA26AI71). Không train model khác.
Model được runner tự chọn từ `{PKG_REL}/machine/THIS_MACHINE.json` (= `{machine}`) → `{PKG_REL}/protocol/machine_assignment_v1.json`.

{PREREQ}
## Agent làm theo thứ tự
1. Xác nhận nhánh: `git branch --show-current` phải là `{BRANCHES[machine]}`. Sai → dừng, báo người dùng.
2. Hỏi người dùng đường dẫn `bdd100k_det_yolo_v2.zip` (+ `.zip.sha256.json` cạnh nó){' và `bdd100k_insseg_yolo_v1.zip`' if seg else ''}{' và `car_type_cls_v2.zip` + `truck_type_cls_v2.zip`' if vt else ''}. Không tự tải dataset.
3. Chạy **một lệnh** (tạo venv Python 3.11, cài torch 2.11.0 cu128 + `ultralytics==8.4.171`, kiểm môi trường, kiểm sha dataset, smoke, train, đóng gói, chạy gate):
   - Windows PowerShell:
     ```powershell
     & ".\\{PKG_REL.replace('/', chr(92))}\\machine\\run_machine.ps1" -DetZip "D:\\data\\bdd100k_det_yolo_v2.zip"{' -SegZip "D:\\data\\bdd100k_insseg_yolo_v1.zip"' if seg else ''}{' -Kitti "D:\\data\\KITTI\\Tracking"' if heavy else ''}{' -VtCarZip "D:\\data\\car_type_cls_v2.zip" -VtTruckZip "D:\\data\\truck_type_cls_v2.zip"' if vt else ''} -Author "<tên>"
     ```
   - Linux/WSL:
     ```bash
     bash "{PKG_REL}/machine/run_machine.sh" --det-zip /data/bdd100k_det_yolo_v2.zip{' --seg-zip /data/bdd100k_insseg_yolo_v1.zip' if seg else ''}{' --kitti /data/KITTI/Tracking' if heavy else ''}{' --vt-car-zip /data/car_type_cls_v2.zip --vt-truck-zip /data/truck_type_cls_v2.zip' if vt else ''} --author "<tên>"
     ```
   Thêm `-Batch 8` / `--batch 8` **chỉ khi** báo OOM. Bị ngắt → chạy lại y nguyên lệnh.
{seg_step}{chr(10) + "4b. Máy mạnh: `-Kitti`/`--kitti` chạy tracking_protocol_v2 (yolov8s detect, imgsz 960, BoT-SORT) trên report_split -> tracking_v2_<machine> (TRK-01) và xuất `tracks/<model>/track_frames.jsonl` cho yolov8s + yolov8s-seg (OUT-01..03). Thiếu KITTI → các REQ này PENDING; không dùng chuỗi KITTI để tune." if heavy else ""}{chr(10) + "4c. Máy yếu: `-VtCarZip`/`-VtTruckZip` (`--vt-car-zip`/`--vt-truck-zip`) train thêm 2 classifier loại thân xe `yolo11s-cls-car` + `yolo11s-cls-truck` (VTC-01, protocol/vehicle_type_protocol_v1.json, dataset/VEHICLE_TYPE.md) sau yolov10s; thiếu pack → bỏ qua, VTC-01 PENDING. Chạy lại cùng lệnh khi có pack: yolov10s đã xong sẽ được bỏ qua." if vt else ""}
5. Kết thúc: runner in đường dẫn `~/adas_object_work/handoff_{machine}_<thời gian>` và `...gate_report.json`. Báo người dùng: dòng `OVERALL`, trạng thái từng REQ, mAP50-95 từng model, đường dẫn các `best.pt` (trong `manifest.json → external_files`).
6. Gửi thư mục `handoff_{machine}_*` + các `best.pt` cho Triết. Triết gộp 3 máy bằng `{PKG_REL}/machine/submission_tools.py merge`.

## Gate phải đạt trên máy này
`python "{PKG_REL}/gates/gate_handoff.py" --role {machine} --submission <handoff folder>` → mong đợi `READY`: {', '.join(['ART-01', 'ENV-01'] + a['requirements'])}.
- `ENV-01` FAIL → đọc `{PKG_REL}/env/README.md` (thường do ONNX Runtime rơi về CPU, hoặc torch không phải cu128).
- Runtime cuối (RT-01, INT-*) **không** đo ở máy này — chỉ đo trên RTX 4060 laptop.

## Ghi chú máy này
{a['note']}

{COMMON_RULES}
Tài liệu đầy đủ: `{PKG_REL}/README.md`, `{PKG_REL}/REQUIREMENTS.md`, `{PKG_REL}/interfaces/INTERFACES.md`.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, choices=[*BRANCHES, "none"])
    a = ap.parse_args(argv)
    m = None if a.machine == "none" else a.machine
    (REPO / "AGENTS.md").write_text(agents_md(m), encoding="utf-8", newline="\n")
    (REPO / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8", newline="\n")
    note = ("base branch: no machine" if m is None else f"{ASSIGN[m]['tier']} -> {', '.join(ASSIGN[m]['train'])}; branch {BRANCHES[m]}")
    (PKG / "machine" / "THIS_MACHINE.json").write_text(json.dumps({"machine": m, "note": note}, indent=2, ensure_ascii=False) + "\n",
                                                        encoding="utf-8", newline="\n")
    print("wrote AGENTS.md, CLAUDE.md, THIS_MACHINE.json for", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
