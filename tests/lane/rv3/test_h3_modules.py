"""H3 helpers: rain/night augmentation keeps the validity mask; path conversion; range sampler argument checks."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_augment_rain_night_respects_mask_and_shape():
    from adas_baselines.lane.rv3.c15 import augment_rain_night
    x = torch.zeros(8, 2, 101, 51)
    x[:, 1, :50] = 1.0
    x[:, 0, :50] = 2.0
    y = augment_rain_night(x, np.random.default_rng(0))
    assert y.shape == x.shape
    assert torch.all(y[:, 1] == x[:, 1])
    assert torch.all(y[:, 0, 60:] == 0)                     # rows without evidence stay zero (noise/blur are masked)
    assert torch.all(x[:, 0, :50] == 2.0)                    # input not modified in place


def test_win_path_converts_wsl_mounts():
    from adas_baselines.lane.rv3.c15 import win_path
    assert win_path(Path("/mnt/e/FA26AI71_Quan/x.pt")).endswith("FA26AI71_Quan/x.pt")


def test_range_sampler_rejects_bad_range(tmp_path):
    from adas_baselines.lane.rv3.bdd_range import sample_range
    with pytest.raises(ValueError):
        sample_range("x.json", str(tmp_path), 10, 5, 800.0, str(tmp_path / "o.npz"))
