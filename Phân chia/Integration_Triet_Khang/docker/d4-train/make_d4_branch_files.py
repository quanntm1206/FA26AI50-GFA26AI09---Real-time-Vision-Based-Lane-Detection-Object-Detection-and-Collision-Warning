"""Write D4 branch files (does not read protocol/machine_assignment).

  python make_d4_branch_files.py --machine m2_friend [--repo-root <repo>]

Writes <repo>/AGENTS.md, <repo>/CLAUDE.md (@AGENTS.md), and
<repo>/Phân chia/Integration_Triet_Khang/docker/d4-train/THIS_D4_MACHINE.json.
`--machine none` writes the base branch (machine null, no jobs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
REPO = PKG.parents[1]
PKG_REL = "Phân chia/Integration_Triet_Khang"
D4_REL = f"{PKG_REL}/docker/d4-train"
JOBS_FILE = HERE / "jobs.json"

BRANCHES = {
    "m1_quan": "object/d4-20261020-m1-quan-foldA",
    "m2_friend": "object/d4-20261020-m2-friend-foldB",
}
BASE_BRANCH = "object/d4-20261020-base"

FORBIDDEN = f"""## Luật cấm
- Không đổi hyperparameter. Ngoại lệ duy nhất: `batch` khi CUDA OOM, và lần giảm đó được ghi tự động (`batch_override`). Không tự sửa recipe trong `jobs.json`.
- Không commit và không push data, weight (`*.pt`), hoặc log có ảnh.
- Không sửa `{PKG_REL}/protocol/*.json` hay `{PKG_REL}/contracts/*`.
- Chỉ push đúng nhánh của máy mình. Không force-push.
- Hỏi người trước khi cài phần mềm hệ thống (driver NVIDIA, Docker, WSL).
- Không mở và không upload ảnh trong thư mục data đi nơi nào khác ngoài thư mục kết quả Drive đã chỉ.
"""


def load_job_ids(machine: str | None) -> list[str]:
    doc = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    if machine is None:
        return []
    return [job["id"] for job in doc["jobs"] if job.get("machine") == machine]


def agents_md(machine: str | None) -> str:
    guide = f"Read `{D4_REL}/AGENTS_D4.md` and follow it step by step."
    if machine is None:
        rows = "\n".join(f"- `{branch}` — `{name}`" for name, branch in BRANCHES.items())
        return f"""# AGENTS.md — nhánh gốc D4 (`{BASE_BRANCH}`)

Nhánh này là base. `{D4_REL}/THIS_D4_MACHINE.json` có `machine: null`. Không train job nào trên nhánh này.
Mỗi máy checkout đúng nhánh của máy đó:

{rows}

{guide}

{FORBIDDEN}"""
    branch = BRANCHES[machine]
    jobs = load_job_ids(machine)
    listed = ", ".join(f"`{job}`" for job in jobs)
    return f"""# AGENTS.md — D4 máy `{machine}` · nhánh `{branch}`

Máy: `{machine}`. Nhánh: `{branch}`.
Jobs: {listed}.

{guide}

{FORBIDDEN}"""


def write_files(machine: str | None, repo: Path) -> None:
    branch = BASE_BRANCH if machine is None else BRANCHES[machine]
    jobs = load_job_ids(machine)
    (repo / "AGENTS.md").write_text(agents_md(machine), encoding="utf-8", newline="\n")
    (repo / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8", newline="\n")
    dest = repo / PKG_REL / "docker" / "d4-train" / "THIS_D4_MACHINE.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"machine": machine, "branch": branch, "jobs": jobs}
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote AGENTS.md, CLAUDE.md, {dest.relative_to(repo).as_posix()} for {machine}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, choices=[*BRANCHES, "none"])
    ap.add_argument("--repo-root", type=Path, default=None)
    args = ap.parse_args(argv)
    machine = None if args.machine == "none" else args.machine
    repo = args.repo_root.resolve() if args.repo_root else REPO
    write_files(machine, repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
