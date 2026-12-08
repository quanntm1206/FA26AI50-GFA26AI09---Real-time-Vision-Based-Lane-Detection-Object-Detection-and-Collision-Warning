"""Synthetic tests: two-view self-calibration recovers random K with rotation, refuses pure translation;
angular VP fit recovers K with outlier pairs."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")  # .venv (CUDA) has no scipy; the focal module runs in .venv_paper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.focal import iac, twoview  # noqa: E402
from test_focal_iac import kmat, manhattan_vps, pairs_from, rand_rot, rot  # noqa: E402

W, H = 1242, 375
KW = dict(
    min_rot_deg=1.0,
    min_turning=8,
    fov_min_deg=20,
    fov_max_deg=120,
    n_starts=5,
    n_boot=20,
    block=3,
    max_ci_rel=0.05,
    seed=0,
)


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def synth_pairs(rng, K, n_pairs, yaw_deg, noise_px=0.0):
    pairs = []
    for _ in range(n_pairs):
        X = np.c_[
            rng.uniform(-20, 20, 400), rng.uniform(-3, 3, 400), rng.uniform(5, 80, 400)
        ]
        R = rot(
            [
                0,
                np.deg2rad(rng.uniform(-yaw_deg, yaw_deg)),
                np.deg2rad(rng.uniform(-0.3, 0.3)),
            ]
        )
        t = np.array([rng.uniform(-0.2, 0.2), 0, -1.0])
        x1 = (K @ X.T).T
        x2 = (K @ (R @ X.T + t[:, None])).T
        ok = x2[:, 2] > 0.5
        p1 = x1[ok, :2] / x1[ok, 2:]
        p2 = x2[ok, :2] / x2[ok, 2:]
        p1 = p1 + rng.normal(scale=noise_px, size=p1.shape)
        p2 = p2 + rng.normal(scale=noise_px, size=p2.shape)
        Ki = np.linalg.inv(K)
        F = Ki.T @ skew(t) @ R @ Ki
        if noise_px > 0:  # estimate F from the noisy points as the real pipeline does
            import cv2

            F, _ = cv2.findFundamentalMat(p1, p2, cv2.FM_8POINT)
        pairs.append((F / np.linalg.norm(F), p1, p2))
    return pairs


def test_recovers_random_K_with_rotation():
    rng = np.random.default_rng(0)
    for _ in range(5):
        fov = np.deg2rad(rng.uniform(40, 100))
        f = 0.5 * W / np.tan(fov / 2)
        K = kmat(f, W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-30, 30))
        r = twoview.estimate(synth_pairs(rng, K, 20, 8.0), W, H, **KW)
        assert r.status == "ok", r
        assert (
            abs(r.f / f - 1) < 1e-3
            and abs(r.cx - K[0, 2]) < 1.0
            and abs(r.cy - K[1, 2]) < 1.0
        )


def test_pure_translation_is_refused():
    rng = np.random.default_rng(1)
    K = kmat(721.5, 609.6, 172.9)
    r = twoview.estimate(synth_pairs(rng, K, 20, 0.0), W, H, **KW)
    assert r.status != "ok"


def test_angular_vp_fit_with_outlier_pairs():
    rng = np.random.default_rng(2)
    K = kmat(718.9, 607.2, 185.2)
    vps = [manhattan_vps(K, rand_rot(rng, 50)) for _ in range(80)]
    pi, pj = pairs_from(vps)
    for b in rng.choice(len(pi), size=len(pi) // 3, replace=False):
        pj[b] = (K @ rand_rot(rng, 180)).T[0]  # a third of the pairs are not orthogonal
    r = iac.solve_angular(
        pi,
        pj,
        W,
        H,
        sigma=np.sin(np.deg2rad(1.0)),
        fov_min_deg=20,
        fov_max_deg=120,
        n_starts=5,
    )
    assert r.status == "ok" and abs(r.f / 718.9 - 1) < 0.01


def test_equivariance_exact_on_synthetic():
    # scaling the image by s scales the recovered f and principal point by s (no camera value is built in)
    rng = np.random.default_rng(5)
    K = kmat(721.5, 609.6, 172.9)
    pairs = synth_pairs(rng, K, 20, 8.0)
    base = twoview.estimate(pairs, W, H, **KW)
    S = np.diag([0.6, 0.6, 1.0])
    Si = np.linalg.inv(S)
    scaled = [((Si.T @ F @ Si) / np.linalg.norm(Si.T @ F @ Si), 0.6 * a, 0.6 * b) for F, a, b in pairs]
    r = twoview.estimate(scaled, int(0.6 * W), int(0.6 * H), **KW)
    assert base.status == r.status == "ok"
    assert abs(r.f / (0.6 * base.f) - 1) < 1e-3 and abs(r.cx - 0.6 * base.cx) < 0.5
