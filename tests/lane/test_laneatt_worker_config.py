from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_laneatt_dataloaders_use_configurable_workers() -> None:
    runner = (
        PROJECT_ROOT / "external/lane/laneatt/lib/runner.py"
    ).read_text(encoding="utf-8")

    assert "return int(self.cfg['workers']) if 'workers' in self.cfg else 8" in runner
    assert runner.count("num_workers=self._data_loader_workers()") == 3


def test_laneatt_launcher_disables_forked_workers_in_wsl() -> None:
    launcher = (PROJECT_ROOT / "scripts/train_official_lane.sh").read_text(
        encoding="utf-8"
    )

    assert "cfg['workers'] = 0" in launcher
    assert "laneatt-configurable-workers.patch" in launcher
    assert 'git -C "$REPO" apply' in launcher


def test_laneatt_worker_patch_is_tracked_for_clean_checkouts() -> None:
    patch = (
        PROJECT_ROOT / "patches/laneatt-configurable-workers.patch"
    ).read_text(encoding="utf-8")

    assert "num_workers=self._data_loader_workers()" in patch
    assert "return int(self.cfg.get('workers', 8))" in patch
