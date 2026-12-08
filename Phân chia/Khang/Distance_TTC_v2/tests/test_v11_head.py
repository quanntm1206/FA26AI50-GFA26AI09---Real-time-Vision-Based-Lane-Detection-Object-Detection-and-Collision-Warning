import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.v11 import head as H


def test_target_and_apply_roundtrip():
    gt, z = np.array([10.0, 20.0, 5.0]), np.array([8.0, 25.0, 5.0])
    r = H.build_target(gt, z)
    assert np.allclose(r, np.log(gt / z))
    assert np.allclose(H.apply_residual(z, r), gt)            # FUc+R with the exact residual recovers GT


def test_target_is_clipped():
    r = H.build_target([100.0, 0.01], [1.0, 1.0])
    assert np.allclose(r, [H.R_CLIP, -H.R_CLIP])


def test_geometry_vector_values_and_border_flags():
    # box fully inside: 100x50 px at (300..400, 200..250); fx=fy=700, cx=600, cy=180, image 1200x370
    g = H.geom_vector([300], [200], [400], [250], ["Pedestrian"], [700], [700], [600], [180], [1200], [370], [20.0])
    assert g.shape == (1, H.GEOM_DIM) and g.dtype == np.float32
    exp = [np.log(50 / 700), np.log(100 / 700), (350 - 600) / 700, (200 - 180) / 700, (250 - 180) / 700, np.log(2.0)]
    assert np.allclose(g[0, :6], exp, atol=1e-6)
    assert g[0, 6:10].tolist() == [0, 0, 0, 0]
    assert g[0, 10:16].tolist() == [0, 0, 0, 0, 1, 0]          # Pedestrian one-hot
    assert np.isclose(g[0, 16], np.log(20.0))


def test_border_flags_use_the_box_only():
    t = H.touches_border([0.0, 1000, 10, 10], [10, 10, 0, 10], [50, 1242, 60, 60], [60, 60, 60, 375], 1242, 375)
    assert t.tolist() == [[True, False, False, False], [False, True, False, False], [False, False, True, False], [False, False, False, True]]


def test_fusion_per_object_sigma():
    lz = np.log(np.array([[10.0, 10.0], [20.0, 20.0]]))
    # equal sigma -> geometric mean; very different sigma -> the precise estimate wins
    z = H.fuse_log_obj(lz, np.array([[0.1, 0.01], [0.1, 1.0]]))
    assert np.isclose(z[0], np.sqrt(200.0))
    assert abs(z[1] - 10.0) < 0.05
    # NaN / non-positive sigma drops the estimate; nothing usable -> NaN
    z = H.fuse_log_obj(np.array([[np.log(10.0), np.nan], [np.log(20.0), np.nan]]), np.array([[0.1, np.nan], [0.0, 0.1]]))
    assert np.isclose(z[0], 10.0) and np.isnan(z[1])


def test_cluster_folds_keep_clusters_whole_and_balanced():
    rng = np.random.RandomState(0)
    cl = rng.randint(0, 300, size=3000)
    f = H.cluster_folds(cl, 5, 17)
    for c in np.unique(cl):
        assert len(set(f[cl == c])) == 1
    sizes = np.bincount(f, minlength=5)
    assert sizes.min() > 0.9 * sizes.max()
    assert (H.cluster_folds(cl, 5, 17) == f).all()


def test_jitter_and_crop_shapes():
    rng = np.random.RandomState(0)
    b = np.array([[0.0, 100, 50, 160], [500, 200, 700, 300]])
    j = H.jitter_boxes(b, [1242, 1242], [375, 375], rng)
    assert (j[:, 2] - j[:, 0] >= 4).all() and (j[:, 3] - j[:, 1] >= 4).all() and (j >= 0).all() and (j[:, [0, 2]] <= 1242).all()
    img = np.zeros((375, 1242, 3), np.uint8)
    assert H.crop_box(img, b[0], 64).shape == (64, 64, 3)       # box on the border: crop clipped, no error


def test_model_forward_geometry_only_is_identity_at_init():
    import torch
    m = H.make_model(False, np.zeros(H.GEOM_DIM), np.ones(H.GEOM_DIM), pretrained=False)
    out = m(torch.zeros(3, 3, 8, 8), torch.randn(3, H.GEOM_DIM))
    assert out.shape == (3, 2) and torch.allclose(out[:, 0], torch.zeros(3)) and torch.allclose(out[:, 1], torch.full((3,), float(np.log(0.2))))
    assert H.nll(out[:, 0], out[:, 1], torch.zeros(3)).item() < 0       # sigma 0.2, zero error
