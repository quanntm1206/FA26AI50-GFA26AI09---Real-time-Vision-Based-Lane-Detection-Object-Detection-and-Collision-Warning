"""scripts/pack_models.py + scripts/fetch_models.py on a tiny fake models tree (no network, no real weights)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import fetch_models  # noqa: E402
import pack_models  # noqa: E402


@pytest.fixture
def tree(tmp_path, monkeypatch):
    for var in ("MODELS_REPO", "MODELS_TAG", "MODELS_BASE_URL"):  # CI sets MODELS_TAG globally
        monkeypatch.delenv(var, raising=False)
    src = tmp_path / "src"
    for rel, data in {"object/yolov8s_best.pt": b"pt", "object/d1_rfs_960.onnx": b"o1", "marking_c16_ensemble.onnx": b"m",
                      "lane_onnx/clrnet-r18.onnx": b"c", "lane_artifacts/a/x.json": b"{}", "lane_artifacts/y.txt": b"y"}.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(pack_models, "LOCK", lock)
    monkeypatch.setattr(fetch_models, "LOCK", lock)
    return src, tmp_path


def test_pack_is_deterministic_and_writes_sums(tree, monkeypatch):
    src, tmp = tree
    rows1 = pack_models.build_assets(src, tmp / "o1")
    rows2 = pack_models.build_assets(src, tmp / "o2")
    assert rows1 == rows2  # same tree -> same sizes and sha256 (tar mtime/uid fixed)
    assert [r["asset"] for r in rows1][-1] == "lane_artifacts.tar.gz"


def test_fetch_local_src_verifies_and_is_idempotent(tree, monkeypatch, capsys):
    src, tmp = tree
    rows = pack_models.build_assets(src, tmp / "rel")
    pack_models.LOCK.write_text(json.dumps({"version": 1, "default_base_url": "http://x", "files": rows}))
    dst = tmp / "dst"
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(dst), "--local-src", str(src)])
    assert fetch_models.main() == 0
    assert (dst / "lane_artifacts/a/x.json").read_bytes() == b"{}" and (dst / "object/yolov8s_best.pt").read_bytes() == b"pt"
    assert fetch_models.main() == 0 and "cached" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(dst), "--check"])
    assert fetch_models.main() == 0


def test_fetch_rejects_sha_mismatch(tree, monkeypatch):
    src, tmp = tree
    rows = pack_models.build_assets(src, tmp / "rel")
    rows[0]["sha256"] = "0" * 64
    pack_models.LOCK.write_text(json.dumps({"version": 1, "default_base_url": "http://x", "files": rows}))
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(tmp / "dst"), "--local-src", str(src)])
    with pytest.raises(SystemExit, match="sha256"):
        fetch_models.main()
    assert not (tmp / "dst/object/yolov8s_best.pt").exists()


class _FakeResp:
    def __init__(self, data: bytes):
        self._d, self._i = data, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        out, self._i = self._d[self._i:self._i + n], self._i + n
        return out


def _published(tree):
    """lock for the fake tree + the release assets by name (what GitHub would serve)."""
    src, tmp = tree
    rel = tmp / "rel"
    rows = pack_models.build_assets(src, rel)
    pack_models.LOCK.write_text(json.dumps({
        "version": 1, "default_base_url": "https://github.com/own/repo/releases/download/t1", "files": rows}))
    return src, tmp, {r["asset"]: (rel / r["asset"]).read_bytes() for r in rows}


def test_fetch_from_release_by_repo_and_tag(tree, monkeypatch):
    _src, tmp, assets = _published(tree)
    seen = []

    def fake_urlopen(url, timeout):
        seen.append(url)
        return _FakeResp(assets[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("MODELS_BASE_URL", raising=False)
    dst = tmp / "dst"
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(dst), "--repo", "me/proj", "--tag", "v9"])
    assert fetch_models.main() == 0
    assert seen and all(u.startswith("https://github.com/me/proj/releases/download/v9/") for u in seen)
    assert (dst / "lane_artifacts/a/x.json").read_bytes() == b"{}"
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(dst), "--check"])
    assert fetch_models.main() == 0


def test_fetch_release_rejects_tampered_asset(tree, monkeypatch):
    _src, tmp, assets = _published(tree)
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", lambda url, timeout: _FakeResp(b"tampered"))
    dst = tmp / "dst"
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(dst), "--tag", "t1"])
    with pytest.raises(SystemExit, match="sha256"):
        fetch_models.main()
    assert not (dst / "object/yolov8s_best.pt").exists()


def test_fetch_release_404_is_a_clear_error(tree, monkeypatch):
    _published(tree)
    import urllib.error

    def boom(url, timeout):
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", boom)
    monkeypatch.setattr(sys, "argv", ["fetch", "--models-dir", str(tree[1] / "dst")])
    with pytest.raises(SystemExit, match="HTTP 404"):
        fetch_models.main()


def test_resolve_base_defaults_env_and_validation(monkeypatch):
    lock = {"default_base_url": "https://github.com/own/repo/releases/download/t1"}
    monkeypatch.delenv("MODELS_BASE_URL", raising=False)
    assert fetch_models.resolve_base(lock, None, None) == lock["default_base_url"]
    assert fetch_models.resolve_base(lock, None, "t2") == "https://github.com/own/repo/releases/download/t2"
    assert fetch_models.resolve_base(lock, "a/b", None) == "https://github.com/a/b/releases/download/t1"
    monkeypatch.setenv("MODELS_BASE_URL", "http://mirror/x")
    assert fetch_models.resolve_base(lock, None, None) == "http://mirror/x"
    with pytest.raises(SystemExit):
        fetch_models.resolve_base(lock, "noslash", "t")
