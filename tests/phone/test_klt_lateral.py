"""amendment 62: scripts/phone/klt_lateral.py on synthetic images (no dataset)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import klt_lateral as kl  # noqa: E402


def _textured_pair(shift=4):
    rng = np.random.default_rng(0)
    img = np.full((400, 600), 128, np.uint8)
    patch = rng.integers(0, 256, (160, 240), dtype=np.uint8)
    img[100:260, 200:440] = patch
    nxt = np.full((400, 600), 128, np.uint8)
    nxt[100:260, 200 + shift:440 + shift] = patch
    return img, nxt


def test_pair_du_shift():
    a, b = _textured_pair(4)
    du, n = kl.pair_du(a, b, (200, 100, 440, 260))
    assert du is not None and abs(du - 4) < 0.3
    assert n >= 5


def test_pair_du_flat():
    flat = np.full((400, 600), 100, np.uint8)
    du, n = kl.pair_du(flat, flat.copy(), (200, 100, 440, 260))
    assert du is None and n < 5


CAL = {"cx": 300.0, "v0": 100.0, "H": 1.4}


def test_v_lat_klt():
    rows = pd.DataFrame({"t_s": [0.0, 0.1, 0.2], "y2": [200.0, 200.0, 200.0]})
    assert kl.v_lat_klt(rows, [4.0, 6.0], CAL) == pytest.approx(0.7)
    assert kl.v_lat_klt(rows, [None, None], CAL) is None


def _box_rows(xc, t, y2=200.0):
    return pd.DataFrame({"t_s": t, "x1": np.asarray(xc) - 10.0, "x2": np.asarray(xc) + 10.0, "y2": [y2] * len(t)})


def test_v_lat_box():
    t = [0.0, 0.1, 0.2]
    v, case = kl.v_lat_box(_box_rows([300.0, 310.0, 320.0], t), CAL)    # 10 px / 0.1 s * 1.4 / 100 = 1.4 m/s
    assert case == "ls" and v == pytest.approx(1.4)
    v, case = kl.v_lat_box(_box_rows([300.0, 310.0], t[:2]), CAL)
    assert case == "2pt" and v == pytest.approx(1.4)
    assert kl.v_lat_box(_box_rows([300.0], t[:1]), CAL) == (None, None)


def test_auc():
    assert kl.auc([3, 4], [1, 2]) == 1.0
    assert kl.auc([1], [1]) == 0.5
