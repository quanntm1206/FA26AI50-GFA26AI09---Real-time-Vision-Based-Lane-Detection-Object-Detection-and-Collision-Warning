"""Python mirror of LaneCleaner.kt (app_fps_protocol_v1 amendment 1d, v3: tolerances grow with distance, see tol()): each decoded student lane (points (x, y), CULane 1640x590
pixels) is replaced by a robust smooth fit: RANSAC line over every point pair >= MIN_PAIR_DY apart (first best kept) with inliers
within LINE_TOL_PX; least-squares quadratic x(y) on them (a line below 5 points or QUAD_MIN_SPAN px of y); points within FIT_TOL_PX
of that curve, refit once, output (curve(y), y). Lanes with < MIN_POINTS points are dropped. Same constants and order as Kotlin."""

LINE_TOL_PX = 12.0
FIT_TOL_PX = 14.0
FAR_GAIN = 0.5   # v3: tolerance x(1 + FAR_GAIN) at the crop top (y 270) vs the bottom (y 590)
MIN_PAIR_DY = 10.0
QUAD_MIN_SPAN = 40.0
MIN_POINTS = 2
YC, YS = 430.0, 100.0


def tol(y, base):
    return base * (1.0 + FAR_GAIN * min(1.0, max(0.0, (590.0 - y) / 320.0)))


def _curve_x(c, y):
    t = (y - YC) / YS
    return c[0] + c[1] * t + c[2] * t * t


def _solve(m, k):
    for col in range(k):
        piv = col
        for r in range(col + 1, k):
            if abs(m[r][col]) > abs(m[piv][col]):
                piv = r
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(k):
            if r != col:
                f = m[r][col] / m[col][col]
                for s in range(col, k + 1):
                    m[r][s] -= f * m[col][s]
    return [m[i][k] / m[i][i] for i in range(k)]


def _fit(p):
    ys = [q[1] for q in p]
    quad = len(p) >= 5 and (max(ys) - min(ys)) >= QUAD_MIN_SPAN
    k = 3 if quad else 2
    m = [[0.0] * (k + 1) for _ in range(k)]
    for x, y in p:
        t = (y - YC) / YS
        f = (1.0, t, t * t)
        for r in range(k):
            for s in range(k):
                m[r][s] += f[r] * f[s]
            m[r][k] += f[r] * x
    sol = _solve(m, k)
    if sol is None:
        return [sum(q[0] for q in p) / len(p), 0.0, 0.0]
    return [sol[0], sol[1], sol[2] if quad else 0.0]


def fit_lane(pts, scale_x=1.0):
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) < 3:
        return pts
    best_a = best_b = 0.0
    best_n = -1
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dy = pts[j][1] - pts[i][1]
            if abs(dy) < MIN_PAIR_DY:
                continue
            b = (pts[j][0] - pts[i][0]) / dy
            a = pts[i][0] - b * pts[i][1]
            n = sum(1 for x, y in pts if abs(x - (a + b * y)) <= tol(y, LINE_TOL_PX) * scale_x)
            if n > best_n:
                best_n, best_a, best_b = n, a, b
    if best_n < 0:
        return pts
    inl = [p for p in pts if abs(p[0] - (best_a + best_b * p[1])) <= tol(p[1], LINE_TOL_PX) * scale_x]
    c = _fit(inl)
    inl = [p for p in pts if abs(p[0] - _curve_x(c, p[1])) <= tol(p[1], FIT_TOL_PX) * scale_x]
    if len(inl) < MIN_POINTS:
        return []
    c = _fit(inl)
    return [(_curve_x(c, y), y) for _, y in inl]


def clean(lanes, scale_x=1.0):
    out = []
    for ln in lanes:
        r = fit_lane(ln, scale_x)
        if len(r) >= MIN_POINTS:
            out.append(r)
    return out
