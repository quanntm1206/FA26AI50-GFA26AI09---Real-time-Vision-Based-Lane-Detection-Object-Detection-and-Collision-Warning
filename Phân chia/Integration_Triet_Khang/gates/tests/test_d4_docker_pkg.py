"""D4 Docker package (Drop 1): jobs file, branch files, run gate, yaml rewrite. No docker, torch, or GPU."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
D4 = PKG / "docker" / "d4-train"
REPO = PKG.parents[1]
sys.path[:0] = [str(D4)]
import d4_job  # noqa: E402

RECIPE_KEYS = {
    "epochs", "lr0", "imgsz", "batch", "patience", "optimizer", "seed",
    "deterministic", "h_repeat", "s_repeat", "ignore_mask",
}
STEP_HEADERS = (
    "Mục tiêu", "Luật cấm", "Bước 0", "Bước 1", "Bước 2", "Bước 3", "Bước 4",
    "Bước 5", "Bước 6", "Bước 7", "Báo cáo", "Bảng lỗi thường gặp", "Theo dõi tiến trình",
)
RUN_STEPS = ("preflight", "build", "setup", "smoke", "run", "all")
NEW_FILES = (
    REPO / ".dockerignore",
    D4 / "Dockerfile",
    D4 / "d4_job.py",
    D4 / "jobs.json",
    D4 / "run_jobs.ps1",
    D4 / "make_d4_branch_files.py",
    D4 / "AGENTS_D4.md",
    D4 / "README.md",
    Path(__file__),
)


def _jobs() -> dict:
    return json.loads((D4 / "jobs.json").read_text(encoding="utf-8"))


def test_jobs_json_shape():
    doc = _jobs()
    assert doc["schema"] == "d4-jobs-v1" and doc["date"] == "20261020"
    assert "pack" not in doc
    assert doc["machines"]["m1_quan"]["pack"] == {
        "name": "d4_pack_v1.zip",
        "sha256": "25006888e8982d159c492c743650a7399fc7055b3b614581b9bbddc544ba183b",
    }
    assert doc["machines"]["m2_friend"]["pack"] == {
        "name": "d4_pack_foldB.zip",
        "sha256": "5e6a8a63a8c311834a0a6bc4978a8fd6c5c9221227ab10848ea34e327307dbf6",
    }
    assert set(doc["machines"]) == {"m1_quan", "m2_friend"}
    assert doc["machines"]["m1_quan"]["branch"] == "object/d4-20261020-m1-quan-foldA"
    assert doc["machines"]["m2_friend"]["branch"] == "object/d4-20261020-m2-friend-foldB"
    jobs = doc["jobs"]
    ids = [j["id"] for j in jobs]
    assert len(ids) == 20 and len(set(ids)) == 20  # 12 d4 + 2 smoke + 3 d41 + 3 d4h (R9 human-only ablation)
    train = [j for j in jobs if j["id"].startswith("d4_fold")]
    smoke = [j for j in jobs if j["id"].startswith("smoke_")]
    assert len(train) == 12 and {j["id"] for j in smoke} == {"smoke_m1_quan", "smoke_m2_friend"}
    assert all(j["status"] == "ready" and j["machine"] == j["id"].removeprefix("smoke_") for j in smoke)
    expected = {
        f"d4_fold{fold}_s{seed}_mask{mask}"
        for fold in ("A", "B")
        for seed in (17, 29, 43)
        for mask in ("on", "off")
    }
    assert {j["id"] for j in train} == expected
    for job in train:
        fold = job["id"].split("_")[1][-1]
        assert job["fold"] == fold
        assert job["machine"] == ("m1_quan" if fold == "A" else "m2_friend")
        assert job["parent"] == "d1_rfs" and job["status"] == "ready"
        recipe = job["recipe"]
        assert set(recipe) == RECIPE_KEYS
        assert recipe["epochs"] == 12 and recipe["lr0"] == 0.002 and recipe["imgsz"] == 960
        assert recipe["batch"] == 16 and recipe["patience"] == 5 and recipe["optimizer"] == "SGD"
        assert recipe["seed"] == int(job["id"].split("_s")[1].split("_")[0])
        assert recipe["deterministic"] is True and recipe["h_repeat"] == 10 and recipe["s_repeat"] == 2
        assert recipe["ignore_mask"] is job["id"].endswith("maskon")
    d41 = [j for j in jobs if j["id"].startswith("d41_")]
    assert {j["id"] for j in d41} == {f"d41_foldA_s{seed}_maskon" for seed in (17, 29, 43)}
    mask_on = next(j for j in train if j["id"] == "d4_foldA_s17_maskon")
    for job in d41:
        assert job["fold"] == "A" and job["machine"] == "m1_quan" and job["status"] == "ready"
        assert job["parent"] == "d1_rfs" and job["pack"] == "d4_pack_v2"
        assert job["recipe"] == {**mask_on["recipe"], "seed": job["recipe"]["seed"]}
        assert job["recipe"]["ignore_mask"] is True
    d4h = [j for j in jobs if j["id"].startswith("d4h_")]
    assert {j["id"] for j in d4h} == {f"d4h_foldA_s{seed}_honly" for seed in (17, 29, 43)}
    for job in d4h:  # human labels only: silver repeat 0, otherwise the d41 recipe
        assert job["pack"] == "d4_pack_v2" and job["machine"] == "m1_quan"
        assert job["recipe"] == {**mask_on["recipe"], "seed": job["recipe"]["seed"], "s_repeat": 0, "ignore_mask": False}
        assert job["recipe"]["seed"] == int(job["id"].split("_s")[1].split("_")[0])
    assert all(j["machine"] == "m1_quan" for j in jobs if "foldA" in j["id"])
    assert all(j["machine"] == "m2_friend" for j in jobs if "foldB" in j["id"])
    assert not any(j["machine"] == "m1_quan" and "foldB" in j["id"] for j in jobs)
    assert not any(j["machine"] == "m2_friend" and "foldA" in j["id"] for j in jobs)


def test_make_d4_branch_files_m2(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    script = D4 / "make_d4_branch_files.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--machine", "m2_friend", "--repo-root", str(repo)],
        check=False, capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    agents = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert "AGENTS_D4.md" in agents and "object/d4-20261020-m2-friend-foldB" in agents
    assert (repo / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
    machine_path = repo / "Phân chia" / "Integration_Triet_Khang" / "docker" / "d4-train" / "THIS_D4_MACHINE.json"
    machine = json.loads(machine_path.read_text(encoding="utf-8"))
    expected = [j["id"] for j in _jobs()["jobs"] if j["machine"] == "m2_friend"]
    assert machine == {
        "machine": "m2_friend",
        "branch": "object/d4-20261020-m2-friend-foldB",
        "jobs": expected,
    }
    fold_b = [j["id"] for j in _jobs()["jobs"] if j["id"].startswith("d4_foldB_")]
    assert machine["jobs"] == fold_b + ["smoke_m2_friend"]


def _run_job(job_id: str, machine_file: Path, jobs_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(D4 / "d4_job.py"), "run", "--job", job_id,
         "--jobs", str(jobs_path or (D4 / "jobs.json")),
         "--machine-file", str(machine_file)],
        check=False, capture_output=True, text=True, encoding="utf-8",
    )


def test_run_pending_data_and_other_machine(tmp_path: Path):
    machine_file = tmp_path / "THIS_D4_MACHINE.json"
    fold_b = [j["id"] for j in _jobs()["jobs"] if j["machine"] == "m2_friend"]
    machine_file.write_text(json.dumps({
        "machine": "m2_friend",
        "branch": "object/d4-20261020-m2-friend-foldB",
        "jobs": fold_b,
    }), encoding="utf-8")
    pending_doc = _jobs()
    for job in pending_doc["jobs"]:
        if str(job["id"]).startswith("d4_fold"):
            job["status"] = "pending_data"
    pending_jobs = tmp_path / "jobs_pending.json"
    pending_jobs.write_text(json.dumps(pending_doc), encoding="utf-8")
    pending = _run_job("d4_foldB_s17_maskon", machine_file, pending_jobs)
    assert pending.returncode == 3
    assert "pending_data" in pending.stdout
    other = _run_job("d4_foldA_s17_maskon", machine_file)
    assert other.returncode != 0 and other.returncode != 3
    assert "refuse" in other.stdout


def test_rewrite_data_yaml_path():
    sample = "path: C:/Users/host/bdd100k_det_yolo\ntrain: images/train\nval: images/val\nnames:\n  0: car\n"
    out = d4_job.rewrite_data_yaml_path(sample, "/data/bdd100k_det_yolo")
    assert out.splitlines()[0] == "path: /data/bdd100k_det_yolo"
    assert "train: images/train" in out and "val: images/val" in out
    assert "C:/Users/host" not in out and out.endswith("\n")
    quoted = 'path: "/host/data"\ntrain: images/train\n'
    assert d4_job.rewrite_data_yaml_path(quoted, "/data/bdd100k_det_yolo").startswith("path: /data/bdd100k_det_yolo\n")


def test_agents_d4_steps():
    text = (D4 / "AGENTS_D4.md").read_text(encoding="utf-8")
    for header in STEP_HEADERS:
        assert header in text
    for step in RUN_STEPS:
        assert f"run_jobs.ps1 -Step {step}" in text
    assert "<DRIVE_LINK>" in text and "PREFLIGHT PASS" in text and "SMOKE ok=true" in text
    assert "d4_pack_foldB.zip" in text and "https://drive.google.com/file/d/1VxV72HCd6WpdzxbW7Qd6dIRmkVhecFv6/view" in text and "https://drive.google.com/file/d/1f6q65_eyEcQ2SdRRDJsv1y0UCx9dor03/view" in text


def test_train_job_is_drop2_hook():
    with pytest.raises(NotImplementedError):
        d4_job.train_job({"id": "d4_foldB_s17_maskon"}, {"out": "/out/results/d4_foldB_s17_maskon"})


def test_new_files_are_lf():
    for path in NEW_FILES:
        data = path.read_bytes()
        assert b"\r" not in data, path
        assert data.endswith(b"\n")


def test_run_jobs_ps1_contract():
    text = (D4 / "run_jobs.ps1").read_text(encoding="utf-8")
    for piece in ("fa26ai71-d4:", "--gpus all", "--shm-size 8g", "--resume", "m2_friend", r"D:\d4_work",
                  "preflight", "build", "setup", "smoke", "run", "all", "nvidia-smi"):
        assert piece in text
    for folder in ("in", "data", "out", "logs"):
        assert folder in text
    assert "Get-MachinePackName" in text
    assert "d4_pack_blurred.zip" in text
    assert "'--machine', $Machine" in text and "'--in', '/in'" in text


def test_machine_pack_name_fallback_and_setup_pack(tmp_path: Path):
    assert d4_job.machine_pack_name({"machines": {"m2_friend": {}}}, "m2_friend") == "d4_pack_blurred.zip"
    assert d4_job.machine_pack_name({}, "m1_quan") == "d4_pack_blurred.zip"
    doc = {"machines": {"m2_friend": {"pack": {"name": " d4_pack_foldB.zip ", "sha256": "ab" * 32}}}}
    assert d4_job.machine_pack_name(doc, "m2_friend") == "d4_pack_foldB.zip"
    assert d4_job.resolve_setup_pack_zip(Path("explicit.zip"), None, None, None) == Path("explicit.zip")
    with pytest.raises(SystemExit, match="setup-pack needs"):
        d4_job.resolve_setup_pack_zip(None, None, None, None)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps(doc), encoding="utf-8")
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    zip_path = in_dir / "d4_pack_foldB.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("d4_pack_foldB/pack_index.json", b"{}")
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (in_dir / "d4_pack_foldB.zip.sha256.json").write_text(
        json.dumps({"zip": "d4_pack_foldB.zip", "sha256": sha}) + "\n", encoding="utf-8", newline="\n",
    )
    work = tmp_path / "work"
    assert d4_job.main([
        "setup-pack", "--jobs", str(jobs), "--machine", "m2_friend", "--in", str(in_dir), "--work", str(work),
    ]) == 0
    assert (work / "d4_pack" / "pack_index.json").read_bytes() == b"{}"
    assert d4_job.main([
        "setup-pack", "--jobs", str(jobs), "--machine", "m2_friend", "--in", str(in_dir), "--work", str(work),
    ]) == 0
    (in_dir / "d4_pack_foldB.zip.sha256.json").write_text(
        json.dumps({"sha256": "ff" * 32}) + "\n", encoding="utf-8", newline="\n",
    )
    fresh = tmp_path / "work2"
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        d4_job.main([
            "setup-pack", "--jobs", str(jobs), "--machine", "m2_friend", "--in", str(in_dir), "--work", str(fresh),
        ])
