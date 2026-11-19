"""Synthetic tests for eval_phone_range_kitti_object helpers (no KITTI data)."""
from __future__ import annotations

import importlib.util
import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validation" / "eval_phone_range_kitti_object.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_phone_range_kitti_object", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def test_parse_p2():
    text = "P0: 1 0 0 0 0 1 0 0 0 0 1 0\nP2: 721.5 0 609.6 44.9 0 721.5 172.9 0.2 0 0 1 0.003\n"
    assert mod.parse_p2(text) == (721.5, 721.5, 609.6, 172.9)
    with pytest.raises(ValueError):
        mod.parse_p2("P0: 1 0 0 0 0 1 0 0 0 0 1 0\n")


def test_png_size(tmp_path):
    ihdr = struct.pack(">IIBBBBB", 1242, 375, 8, 2, 0, 0, 0)
    chunk = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk)
    assert mod.png_size(p) == (1242, 375)
    bad = tmp_path / "y.png"
    bad.write_bytes(b"notapng" * 4)
    with pytest.raises(ValueError):
        mod.png_size(bad)


def test_metrics_known_values():
    gt = [10.0, 20.0, 40.0, 60.0]
    pred = [11.0, 18.0, 40.0, float("nan")]
    m = mod.metrics(pred, gt)
    assert m["n"] == 3
    assert m["coverage"] == pytest.approx(0.75)
    assert m["absrel_p50"] == pytest.approx(0.1)  # 0.1, 0.1, 0.0 -> median 0.1
    assert m["delta1"] == pytest.approx(1.0)
    assert m["by_bin_absrel_p50"]["40-80"] == pytest.approx(0.0)
    assert m["by_bin_absrel_p50"]["0-10"] is None
    assert mod.metrics([float("nan")], [5.0]) == {"n": 0, "coverage": 0.0}
