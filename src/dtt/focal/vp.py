"""Vanishing points of one image: sequential RANSAC on line segments, least-squares refinement.

A segment supports a vanishing point v when the line from its midpoint to v makes an angle below `inlier_deg` with the
segment (points at infinity: angle between the segment and the direction of v). The score is the summed length of the
supporting segments. After a VP is found its supporting segments are removed and the next one is searched.

A VP is labelled vertical when its supporting segments are on average within `vertical_deg` of the image vertical
(assumption: the camera is roughly upright, as in any driving camera); the others are horizontal.
"""

from dataclasses import dataclass

import numpy as np

from .lines import homogeneous_lines


@dataclass
class VP:
    v: np.ndarray  # homogeneous, unit norm, pixel coordinates
    support: float  # summed length of supporting segments (px)
    n: int  # number of supporting segments
    vertical: bool


def _angles(v: np.ndarray, mid: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Angle (rad) between each segment direction d and the direction from its midpoint to v."""
    if abs(v[2]) > 1e-9 * np.linalg.norm(v[:2]):
        to = v[:2] / v[2] - mid
    else:
        to = np.broadcast_to(v[:2], mid.shape)
    n = np.linalg.norm(to, axis=1)
    c = np.abs(np.sum(to * d, axis=1)) / np.maximum(n, 1e-12)
    return np.arccos(np.clip(c, 0, 1))


def _refine(lines: np.ndarray, w: np.ndarray) -> np.ndarray:
    """v minimising sum w (l . v)^2 with |v| = 1: eigenvector of the smallest eigenvalue of sum w l l^T."""
    M = (lines * w[:, None]).T @ lines
    _, vec = np.linalg.eigh(M)
    return vec[:, 0]


def find_vps(
    segs: np.ndarray,
    rng: np.random.Generator,
    n_vp: int = 3,
    n_iter: int = 300,
    inlier_deg: float = 2.0,
    min_support_frac: float = 0.05,
    min_segments: int = 6,
    vertical_deg: float = 20.0,
    refine_iter: int = 3,
) -> list:
    if len(segs) < 2:
        return []
    lines = homogeneous_lines(segs)
    mid = 0.5 * (segs[:, :2] + segs[:, 2:])
    d = segs[:, 2:] - segs[:, :2]
    length = np.linalg.norm(d, axis=1)
    d = d / length[:, None]
    thr = np.deg2rad(inlier_deg)
    total = float(length.sum())
    alive = np.ones(len(segs), bool)
    out = []
    for _ in range(n_vp):
        idx = np.flatnonzero(alive)
        if len(idx) < max(2, min_segments):
            break
        p = length[idx] / length[idx].sum()
        best, best_score = None, 0.0
        for _ in range(n_iter):
            a, b = rng.choice(idx, size=2, replace=False, p=p)
            v = np.cross(lines[a], lines[b])
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                continue
            v = v / nv
            inl = _angles(v, mid[idx], d[idx]) < thr
            score = float(length[idx][inl].sum())
            if score > best_score:
                best, best_score = v, score
        if best is None:
            break
        v = best
        for _ in range(refine_iter):
            inl = idx[_angles(v, mid[idx], d[idx]) < thr]
            if len(inl) < 2:
                break
            v = _refine(lines[inl], length[inl])
        inl = idx[_angles(v, mid[idx], d[idx]) < thr]
        support = float(length[inl].sum())
        if len(inl) < min_segments or support < min_support_frac * total:
            break
        # vertical: supporting segments close to the image vertical on average (weighted by length)
        ang_vert = np.arccos(np.clip(np.abs(d[inl, 1]), 0, 1))
        vertical = float(np.average(ang_vert, weights=length[inl])) < np.deg2rad(
            vertical_deg
        )
        out.append(
            VP(
                v=v / np.linalg.norm(v),
                support=support,
                n=int(len(inl)),
                vertical=vertical,
            )
        )
        alive[inl] = False
    return out


def orthogonal_pairs(vps: list, width: float, height: float):
    """Pairs assumed orthogonal: (vertical, each of the 2 strongest horizontal) and (horizontal 1, horizontal 2).

    Necessary condition used to drop wrong horizontal pairs (pure geometry, no constant tuned to a camera): for two
    orthogonal directions (v1 - p) . (v2 - p) = -f^2 < 0, so seen from the image centre the two VPs must lie in
    opposite half-planes; the pair is kept only if the angle between (v1 - c0) and (v2 - c0) exceeds 90 degrees.
    Returns (pairs_i, pairs_j, kinds) with kinds in {"vh", "hh"}.
    """
    vert = [v for v in vps if v.vertical]
    hor = sorted([v for v in vps if not v.vertical], key=lambda v: -v.support)[:2]
    pi, pj, kinds = [], [], []
    if vert:
        for h in hor:
            pi.append(vert[0].v)
            pj.append(h.v)
            kinds.append("vh")
    if len(hor) == 2:
        c0 = np.array([0.5 * width, 0.5 * height])

        def direction(v):
            return (
                v[:2] / v[2] - c0
                if abs(v[2]) > 1e-9 * np.linalg.norm(v[:2])
                else v[:2] * np.sign(v[2] or 1.0) * 1e9
            )

        a, b = direction(hor[0].v), direction(hor[1].v)
        if (
            abs(hor[0].v[2]) <= 1e-9 * np.linalg.norm(hor[0].v[:2])
            or abs(hor[1].v[2]) <= 1e-9 * np.linalg.norm(hor[1].v[:2])
            or float(np.dot(a, b)) < 0
        ):
            pi.append(hor[0].v)
            pj.append(hor[1].v)
            kinds.append("hh")
    return pi, pj, kinds
