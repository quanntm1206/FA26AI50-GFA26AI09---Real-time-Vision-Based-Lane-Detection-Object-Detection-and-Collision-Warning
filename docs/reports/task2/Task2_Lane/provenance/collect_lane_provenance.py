"""Collect the provenance of every CULane run reported in the Task 2 lane report (Bảng 4) into the repo.

For each run: seed, checkpoint (path, epoch, SHA-256), config (copied into configs/<run_id>/ and SHA-checked), code
revision used for selection and for the test, val/test F1, and the exact commands, read from
<artifacts>/experiments/<run_id>/validation/checkpoint_selection.json and finalization/test_evaluation_report.json.
Writes lane_run_provenance.json and lane_run_provenance.md next to this script.

  python collect_lane_provenance.py [--artifacts E:/FA26AI71_Quan/artifacts]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

RUNS = ["ufld_screen_seed17", "ufld_confirm_seed29", "ufld_confirm_seed43",
        "laneatt_screen_seed17", "laneatt_confirm_seed29", "laneatt_confirm_seed43",
        "clrnet_confirm_seed17", "clrnet_confirm_seed29", "clrnet_confirm_seed43"]
HERE = Path(__file__).resolve().parent


def win(p: str) -> Path:
    """WSL path (/mnt/e/...) -> Windows path (E:/...)."""
    return Path(p[5].upper() + ":/" + p[7:]) if p.startswith("/mnt/") else Path(p)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f1_of(d):
    """official_culane block: aggregate.f_measure (test, per-scenario report) or f_measure (val)."""
    if not isinstance(d, dict):
        return None
    if isinstance(d.get("aggregate"), dict) and "f_measure" in d["aggregate"]:
        return d["aggregate"]["f_measure"]
    return d.get("f_measure")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="E:/FA26AI71_Quan/artifacts")
    a = ap.parse_args()
    rows = []
    for run in RUNS:
        base = Path(a.artifacts) / "experiments" / run
        sel = json.loads((base / "validation" / "checkpoint_selection.json").read_text(encoding="utf-8"))
        test = json.loads((base / "finalization" / "test_evaluation_report.json").read_text(encoding="utf-8"))
        assert sel["checkpoint_sha256"] == test["checkpoint_sha256"], run
        cfg = win(test["config"])
        cfg_ok = cfg.exists() and sha(cfg) == test["config_sha256"]
        if cfg_ok:
            dst = HERE / "configs" / run
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cfg, dst / cfg.name)
        rows.append({"run_id": run, "model": sel["model"], "seed": sel["seed"], "checkpoint": sel["checkpoint"],
                     "checkpoint_epoch": sel.get("checkpoint_epoch"), "checkpoint_sha256": sel["checkpoint_sha256"],
                     "config": test["config"], "config_sha256": test["config_sha256"],
                     "config_in_repo": f"configs/{run}/{cfg.name}" if cfg_ok else None,
                     "test_used_for_selection": sel["test_used_for_selection"],
                     "code_revision_selection": sel.get("code_revision"), "git_revision_test": test.get("git_revision"),
                     "val_f1": f1_of((sel.get("validation") or {}).get("official_culane")),
                     "test_f1": f1_of(test.get("official_culane")),
                     "selection_command": sel.get("command"), "test_command": test.get("command"),
                     "selected_at": sel.get("created_at"), "tested_at": test.get("created_at")})
    (HERE / "lane_run_provenance.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = ["# Provenance các run CULane trong báo cáo Lane Task 2", "",
          "Sinh tự động bằng `collect_lane_provenance.py`; chi tiết lệnh chạy trong `lane_run_provenance.json`.", "",
          "| Run | Seed | Epoch | Checkpoint SHA-256 (12) | Config SHA-256 (12) | Config trong repo | Commit (chọn / test) | Val F1 | Test F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run_id']} | {r['seed']} | {r['checkpoint_epoch']} | `{r['checkpoint_sha256'][:12]}` | `{r['config_sha256'][:12]}` | "
                  f"{r['config_in_repo'] or 'KHÔNG (file đổi/không thấy)'} | `{(r['code_revision_selection'] or '-')[:7]}` / "
                  f"`{(r['git_revision_test'] or '-')[:7]}` | {r['val_f1'] if r['val_f1'] is None else round(100 * r['val_f1'], 2)} | "
                  f"{r['test_f1'] if r['test_f1'] is None else round(100 * r['test_f1'], 2)} |")
    (HERE / "lane_run_provenance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
