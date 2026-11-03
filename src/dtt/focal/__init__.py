"""Focal length (and principal point) from images only. No calibration file is read anywhere in this package.

iac      orthogonal vanishing points -> image of the absolute conic -> K   (Hartley & Zisserman, MVG 8.6-8.8)
lines    LSD line segments
vp       up to 3 vanishing points per image (sequential RANSAC + least squares)
twoview  fundamental matrices of frame pairs -> K by the equal-singular-value property of E (Mendonca & Cipolla 1999)
ba       windows of a video -> joint poses, points and K by robust reprojection error (self-calibrating BA)
(no fusion: on the dev data the pooled VP estimate is biased, see protocol_v5_focal.json)
api      estimate_focal(...)
"""
