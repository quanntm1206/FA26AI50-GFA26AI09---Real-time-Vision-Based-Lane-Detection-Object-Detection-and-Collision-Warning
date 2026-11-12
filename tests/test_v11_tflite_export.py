"""scripts/96 helpers: numpy MLP (what the app evaluates) and the weight blob layout."""
import importlib.util
import json
from math import erf, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s96", HERE / "scripts" / "96_v11_export_tflite.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def _w(rng):
    return dict(g_mean=rng.randn(17), g_std=rng.rand(17) + 0.5, emb_w=rng.randn(64, 17), emb_b=rng.randn(64),
                w1=rng.randn(128, 1344) * 0.05, b1=rng.randn(128), w2=rng.randn(2, 128), b2=rng.randn(2))


def test_gelu_exact():
    x = np.linspace(-6, 6, 25)
    assert np.allclose(S.gelu(x), [0.5 * v * (1 + erf(v / sqrt(2))) for v in x], atol=1e-12)


def test_blob_roundtrip(tmp_path):
    w = _w(np.random.RandomState(0))
    S.write_mlp(tmp_path / "a.bin", tmp_path / "a.json", w, 17)
    raw = np.fromfile(tmp_path / "a.bin", "<f4")
    meta = json.loads((tmp_path / "a.json").read_text())
    off = 0
    for k in meta["order"]:
        n = int(np.prod(meta["shapes"][k]))
        assert np.allclose(raw[off:off + n].reshape(meta["shapes"][k]), w[k], atol=1e-6)
        off += n
    assert off == raw.size


def test_mlp_shape_and_zero_last_layer():
    rng = np.random.RandomState(1)
    w = _w(rng)
    w["w2"][:] = 0
    out = S.mlp_forward(w, rng.randn(5, 1280).astype(np.float32), rng.randn(5, 17).astype(np.float32))
    assert out.shape == (5, 2) and np.allclose(out, w["b2"], atol=1e-6)
