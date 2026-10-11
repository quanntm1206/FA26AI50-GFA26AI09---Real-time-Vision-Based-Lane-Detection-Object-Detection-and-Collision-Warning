import pytest
from geodepth.config import load_yaml


def test_env_substitution(tmp_path, monkeypatch):
    monkeypatch.setenv("GD_TEST_ROOT", "/data/x")
    p = tmp_path / "c.yaml"
    p.write_text("root: ${GD_TEST_ROOT}\nother: ${GD_MISSING:-fallback}\nn: 3\n", encoding="utf-8")
    cfg = load_yaml(p)
    assert cfg == {"root": "/data/x", "other": "fallback", "n": 3}


def test_missing_env_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("GD_NOPE", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("root: ${GD_NOPE}\n", encoding="utf-8")
    with pytest.raises(KeyError, match="GD_NOPE"):
        load_yaml(p)


def test_paths_do_not_require_unrelated_dataset_roots(monkeypatch):
    from geodepth.config import paths

    for v in ("KITTI_OBJECT_ROOT", "KITTI_TRACKING_ROOT", "HANDOFF_MODELS", "CARLA_ROOT"):
        monkeypatch.delenv(v, raising=False)
    p = paths()
    assert p["kitti_object"] is None and p["kitti_tracking"] is None and p["handoff_models"] is None
