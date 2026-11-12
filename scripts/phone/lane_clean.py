"""Python mirror of LaneCleaner.kt (app_fps_protocol_v1 amendment 1d): split a decoded student lane (points bottom -> top, CULane
1640x590 pixels) into runs where two consecutive points step sideways more than BASE_STEP_PX + SLOPE * |dy|; start from the longest
run and walk outwards (bottom side, then top side), keeping a run when its first point continues from the last kept point within the
same limit; lanes with < MIN_POINTS points are dropped. Same constants as the Kotlin object; used by the PC replica / VAL F1 /
offline clip checks."""

BASE_STEP_PX = 30.0
SLOPE = 6.0
MIN_POINTS = 2


def _ok(a, b, base, slope):
    return abs(b[0] - a[0]) <= base + slope * abs(b[1] - a[1])


def keep_consistent(pts, base=BASE_STEP_PX, slope=SLOPE):
    pts = list(pts)
    if len(pts) < 2:
        return pts
    runs, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or not _ok(pts[i - 1], pts[i], base, slope):
            runs.append(range(start, i))
            start = i
    if len(runs) == 1:
        return pts
    core = max(range(len(runs)), key=lambda r: (len(runs[r]), -r))   # first longest, as Kotlin maxBy
    keep = [False] * len(runs)
    keep[core] = True
    edge = pts[runs[core][0]]
    for r in range(core - 1, -1, -1):
        if _ok(edge, pts[runs[r][-1]], base, slope):
            keep[r] = True
            edge = pts[runs[r][0]]
    edge = pts[runs[core][-1]]
    for r in range(core + 1, len(runs)):
        if _ok(edge, pts[runs[r][0]], base, slope):
            keep[r] = True
            edge = pts[runs[r][-1]]
    return [pts[i] for r in range(len(runs)) if keep[r] for i in runs[r]]


def clean(lanes, base=BASE_STEP_PX, slope=SLOPE, min_points=MIN_POINTS):
    out = []
    for ln in lanes:
        r = keep_consistent(ln, base, slope)
        if len(r) >= min_points:
            out.append(r)
    return out
