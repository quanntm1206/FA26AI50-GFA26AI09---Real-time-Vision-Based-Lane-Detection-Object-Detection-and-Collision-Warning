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
Đọc trước: `{PKG_REL}/README.md`, `{PKG_REL}/REQUIREMENTS.md`.

{COMMON_RULES}"""
    a = ASSIGN[machine]
    models = a["train"]
    seg = [m for m in models if m.endswith("-seg")]
    seg_step = (f"""4. Model seg ({', '.join(seg)}) cần pack `bdd100k_insseg_yolo_v1.zip`. Chưa có pack → runner tự bỏ qua seg, SEG-01/02 = PENDING; báo người dùng, **không** tự tạo dữ liệu seg thay thế.""" if seg else
                "4. Máy này không train segmentation (YOLOv10 không có bản `-seg` chính thức).")
    return f"""# AGENTS.md — máy {a['tier']} · `{machine}` · nhánh `{BRANCHES[machine]}`

**Nhiệm vụ của nhánh này:** train và nộp đúng các model **{', '.join(models)}** của phần Object (dự án ADAS FA26AI71). Không train model khác.
Model được runner tự chọn từ `{PKG_REL}/machine/THIS_MACHINE.json` (= `{machine}`) → `{PKG_REL}/protocol/machine_assignment_v1.json`.

## Agent làm theo thứ tự
1. Xác nhận nhánh: `git branch --show-current` phải là `{BRANCHES[machine]}`. Sai → dừng, báo người dùng.
2. Hỏi người dùng đường dẫn `bdd100k_det_yolo_v1.zip` (+ `.zip.sha256.json` cạnh nó){' và `bdd100k_insseg_yolo_v1.zip`' if seg else ''}. Không tự tải dataset.
3. Chạy **một lệnh** (tạo venv Python 3.11, cài torch 2.11.0 cu128 + `ultralytics==8.4.171`, kiểm môi trường, kiểm sha dataset, smoke, train, đóng gói, chạy gate):
   - Windows PowerShell:
     ```powershell
     & ".\\{PKG_REL.replace('/', chr(92))}\\machine\\run_machine.ps1" -DetZip "D:\\data\\bdd100k_det_yolo_v1.zip"{' -SegZip "D:\\data\\bdd100k_insseg_yolo_v1.zip"' if seg else ''} -Author "<tên>"
     ```
   - Linux/WSL:
     ```bash
     bash "{PKG_REL}/machine/run_machine.sh" --det-zip /data/bdd100k_det_yolo_v1.zip{' --seg-zip /data/bdd100k_insseg_yolo_v1.zip' if seg else ''} --author "<tên>"
     ```
   Thêm `-Batch 8` / `--batch 8` **chỉ khi** báo OOM. Bị ngắt → chạy lại y nguyên lệnh.
{seg_step}
5. Kết thúc: runner in đường dẫn `~/adas_object_work/handoff_{machine}_<thời gian>` và `...gate_report.json`. Báo người dùng: dòng `OVERALL`, trạng thái từng REQ, mAP50-95 từng model, đường dẫn các `best.pt` (trong `manifest.json → external_files`).
6. Gửi thư mục `handoff_{machine}_*` + các `best.pt` cho Triết. Triết gộp 3 máy bằng `{PKG_REL}/machine/submission_tools.py merge`.

## Gate phải đạt trên máy này
`python "{PKG_REL}/gates/gate_handoff.py" --role {machine} --submission <handoff folder>` → mong đợi `READY`: {', '.join(['ART-01', 'ENV-01', 'DET-01', 'DET-02'] + (['SEG-01', 'SEG-02'] if seg else []))}.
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
