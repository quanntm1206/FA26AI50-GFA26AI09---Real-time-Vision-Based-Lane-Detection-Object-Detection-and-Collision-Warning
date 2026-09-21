import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from adas_baselines.lane.lstr import (
    LSTR_OFFICIAL_REVISION,
    build_lstr_culane_config,
    discover_latest_lstr_checkpoint,
)
from scripts import train_lstr_culane
from scripts.train_lstr_culane import prepare_run


ROOT = Path(__file__).resolve().parents[2]


def test_official_lstr_misc_imports_with_modern_torchvision() -> None:
    path = ROOT / "external" / "lane" / "lstr" / "models" / "py_utils" / "misc.py"
    spec = importlib.util.spec_from_file_location("lstr_misc_smoke", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.interpolate)


def test_lstr_screening_config_uses_train_val_without_test_leakage(tmp_path: Path) -> None:
    base = json.loads((ROOT / "external" / "lane" / "lstr" / "config" / "LSTR_CULANE.json").read_text())
    canonical_root = tmp_path / "canonical"
    (canonical_root / "CULane" / "list").mkdir(parents=True)
    config = build_lstr_culane_config(
        base,
        canonical_root=canonical_root,
        run_root=tmp_path / "run",
        train_samples=88_880,
        epochs=15,
        batch_size=16,
        seed=17,
    )

    assert LSTR_OFFICIAL_REVISION == "80874dbbc5d72d14e395b3a6dcc2b648b498acfe"
    assert config["system"]["train_split"] == "train"
    assert config["system"]["val_split"] == "val"
    assert config["system"]["test_split"] == "test"
    assert config["system"]["max_iter"] == 83_325
    assert config["system"]["snapshot"] == 5_555
    assert config["system"]["seed"] == 17
    assert Path(config["system"]["data_dir"]) == canonical_root.resolve()


def test_latest_lstr_checkpoint_discovery(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "cache" / "nnet" / "LSTR_CULANE"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "LSTR_CULANE_5555.pkl").write_bytes(b"one")
    latest = checkpoint_dir / "LSTR_CULANE_11110.pkl"
    latest.write_bytes(b"two")

    assert discover_latest_lstr_checkpoint(tmp_path) == (11_110, latest)


def test_prepare_run_writes_reproducible_config_and_manifest(tmp_path: Path) -> None:
    canonical_root = tmp_path / "canonical"
    list_root = canonical_root / "CULane" / "list"
    list_root.mkdir(parents=True)
    (list_root / "train.txt").write_text("/a.jpg\n/b.jpg\n", encoding="utf-8")
    (list_root / "val.txt").write_text("/c.jpg\n", encoding="utf-8")
    (list_root / "test.txt").write_text("/d.jpg\n", encoding="utf-8")
    run_root = tmp_path / "run"

    report = prepare_run(
        repo_root=ROOT / "external" / "lane" / "lstr",
        canonical_root=canonical_root,
        run_root=run_root,
        epochs=2,
        batch_size=1,
        workers=1,
        seed=17,
    )

    config = json.loads((run_root / "config" / "LSTR_CULANE.json").read_text(encoding="utf-8"))
    assert report["train_samples"] == 2
    assert report["val_samples"] == 1
    assert config["system"]["max_iter"] == 4
    assert report["official_revision"] == LSTR_OFFICIAL_REVISION
    assert len(report["config_sha256"]) == 64


def test_train_run_keeps_relative_run_root_stable_after_official_repo_chdir(
    tmp_path: Path, monkeypatch
) -> None:
    run_root = tmp_path / "run"
    config_root = run_root / "config"
    config_root.mkdir(parents=True)
    config = {"system": {"seed": 17}, "db": {}}
    (config_root / "LSTR_CULANE.json").write_text(json.dumps(config), encoding="utf-8")
    repo_root = tmp_path / "official_repo"
    repo_root.mkdir()

    system_configs = SimpleNamespace(
        max_iter=2,
        dataset="CULane",
        train_split="train",
        val_split="val",
    )

    class FakeDataset:
        def __init__(self, _db_config, _split):
            pass

    def fake_activate(path: Path, _config):
        monkeypatch.chdir(path)
        return system_configs, {"CULane": FakeDataset}

    def fake_train(_training_dbs, _validation_db, *, start_iter, freeze):
        assert start_iter == 0
        assert freeze is False
        checkpoint_dir = run_root / "cache" / "nnet" / "LSTR_CULANE"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "LSTR_CULANE_2.pkl").write_bytes(b"checkpoint")

    monkeypatch.setattr(train_lstr_culane, "_activate_official_repo", fake_activate)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.manual_seed_all", lambda _seed: None)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda _index: "Fake GPU")
    monkeypatch.setitem(sys.modules, "train", SimpleNamespace(train=fake_train))
    monkeypatch.chdir(tmp_path)

    result = train_lstr_culane.train_run(
        repo_root=Path("official_repo"),
        run_root=Path("run"),
        workers=1,
        resume="auto",
    )

    assert result["status"] == "COMPLETE"
    assert result["latest_iteration"] == 2
    assert Path(result["checkpoint"]) == run_root / "cache" / "nnet" / "LSTR_CULANE" / "LSTR_CULANE_2.pkl"
