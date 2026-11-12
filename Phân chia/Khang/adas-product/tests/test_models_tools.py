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
