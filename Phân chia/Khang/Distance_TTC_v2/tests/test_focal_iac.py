"""Synthetic proof-by-test of dtt.focal.iac: exact recovery for random K, robustness to noise, degeneracy refusal."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.focal import iac  # noqa: E402

W, H = 1242, 375


def rand_K(rng, w=W, h=H):
    fov = np.deg2rad(rng.uniform(20, 120))
    f = 0.5 * w / np.tan(fov / 2)
    return f, w / 2 + rng.uniform(-0.15, 0.15) * w, h / 2 + rng.uniform(-0.15, 0.15) * h


def rot(axis_angle):
    a = np.asarray(axis_angle, float)
    th = np.linalg.norm(a)
    if th < 1e-15:
        return np.eye(3)
    k = a / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rand_rot(rng, max_deg=180):
    a = rng.normal(size=3)
    return rot(a / np.linalg.norm(a) * np.deg2rad(rng.uniform(0, max_deg)))


def kmat(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def manhattan_vps(K, R):
    return (K @ R).T  # rows = images of the 3 orthogonal axis directions


def pairs_from(vps_list):
    pi, pj = [], []
    for v in vps_list:
        for a, b in ((0, 1), (0, 2), (1, 2)):
            pi.append(v[a])
            pj.append(v[b])
    return np.array(pi), np.array(pj)


def test_exact_recovery_random_cameras():
    rng = np.random.default_rng(0)
    for _ in range(200):
        f, cx, cy = rand_K(rng)
        K = kmat(f, cx, cy)
        vps = [manhattan_vps(K, rand_rot(rng)) for _ in range(rng.integers(1, 4))]
        r = iac.solve(*pairs_from(vps), W, H)
        assert r.status == "ok", r
        assert (
            abs(r.f / f - 1) < 1e-6 and abs(r.cx - cx) < 1e-4 and abs(r.cy - cy) < 1e-4
        )


def test_points_at_infinity_are_fine():
    f, cx, cy = 721.5, 609.6, 172.9
    K = kmat(f, cx, cy)
    rng = np.random.default_rng(1)
    vps = [manhattan_vps(K, np.eye(3))] + [
        manhattan_vps(K, rand_rot(rng, 40)) for _ in range(3)
    ]
    r = iac.solve(*pairs_from(vps), W, H)
    assert r.status == "ok" and abs(r.f / f - 1) < 1e-6


def test_single_frame_axis_aligned_is_degenerate():
    # one image looking along a world axis: VPs (p, x-inf, y-inf); f does not appear in any equation -> must refuse
    K = kmat(721.5, 609.6, 172.9)
    r = iac.solve(*pairs_from([manhattan_vps(K, np.eye(3))]), W, H)
    assert r.status != "ok"


def test_only_yaw_on_level_camera_cannot_separate_cy():
    # level camera (no pitch/roll), many yaws: vertical VP always at infinity, horizontal VPs on the row cy.
    # f and cx are identifiable; the solver must still return the true values (cy is fixed by the vertical VP)
    K = kmat(718.9, 607.2, 185.2)
    vps = [manhattan_vps(K, rot([0, np.deg2rad(y), 0])) for y in (10, 25, 40, 55, 70)]
    r = iac.solve(*pairs_from(vps), W, H)
    assert r.status == "ok" and abs(r.f / 718.9 - 1) < 1e-6 and abs(r.cy - 185.2) < 1e-4


def test_noise_error_shrinks_with_frames():
    rng = np.random.default_rng(2)
    f = 721.5
    K = kmat(f, 609.6, 172.9)

    def err(n):
        out = []
        for _ in range(40):
            vps = []
            for _ in range(n):
                v = manhattan_vps(K, rand_rot(rng, 60))
                v = v / v[:, 2:3]
                v[:, :2] += rng.normal(scale=2.0, size=(3, 2))
                vps.append(v)
            r = iac.solve(*pairs_from(vps), W, H)
            out.append(abs(r.f / f - 1) if r.status == "ok" else 1.0)
        return float(np.median(out))

    e5, e80 = err(5), err(80)
    assert e80 < e5 and e80 < 0.01


def test_robust_to_a_share_of_non_orthogonal_pairs():
    rng = np.random.default_rng(3)
    f = 707.0
    K = kmat(f, 604.1, 180.5)
    vps = [manhattan_vps(K, rand_rot(rng, 60)) for _ in range(60)]
    pi, pj = pairs_from(vps)
    bad = rng.choice(len(pi), size=len(pi) // 5, replace=False)
    for b in bad:
        pj[b] = (K @ rand_rot(rng, 180)).T[0]  # 20 % wrong partners
    r = iac.solve(pi, pj, W, H)
    assert r.status == "ok" and abs(r.f / f - 1) < 0.02


def test_package_never_reads_files_or_calibration():
    src = Path(__file__).resolve().parents[1] / "src" / "dtt" / "focal"
    for p in src.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        for banned in (
            "kitti_io",
            "tracking_io",
            "read_calib",
            "read_fy",
            "imread",
            "open(",
            "read_text",
            "np.load",
        ):
            assert banned not in text, (p.name, banned)
