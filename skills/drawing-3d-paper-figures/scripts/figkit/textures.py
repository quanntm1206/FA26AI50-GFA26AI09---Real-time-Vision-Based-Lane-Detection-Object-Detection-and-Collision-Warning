"""Procedural textures (pure numpy, deterministic) and image loading for slabs, screens and thumbnails.

Nothing here is AI-generated: scenes are drawn from simple geometry with a fixed seed. For a real paper,
prefer a real frame from your dataset via {"type": "image", "path": "frame.jpg"} (blur faces/plates) and say
in the caption when the synthetic road is used.

Every function returns an RGBA float array (H, W, 4) in [0, 1]. Coordinates are normalised: x right, y down.
"""
import numpy as np


# ----------------------------------------------------------------------------- raster helpers
def _canvas(h, w, rgb):
    a = np.ones((h, w, 4))
    a[..., :3] = rgb
    return a


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def _poly_mask(h, w, pts):
    """Boolean mask of a polygon given in normalised coordinates."""
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx + 0.5) / w, (yy + 0.5) / h
    inside = np.zeros((h, w), bool)
    n = len(pts)
    for i in range(n):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
    return inside


def _fill(img, mask, rgb, alpha=1.0):
    img[mask, :3] = img[mask, :3] * (1 - alpha) + np.asarray(rgb, float) * alpha


def _circle(img, cx, cy, r, rgb, alpha=1.0, aspect=None):
    h, w = img.shape[:2]
    aspect = aspect or (w / h)
    yy, xx = np.mgrid[0:h, 0:w]
    m = (((xx + 0.5) / w - cx) * aspect) ** 2 + ((yy + 0.5) / h - cy) ** 2 <= r ** 2
    _fill(img, m, rgb, alpha)


def _polyline(img, pts, width, rgb, alpha=1.0, dash=None):
    """Thick poly-line (width in normalised x units) drawn as one quad per segment."""
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts, pts[1:])):
        if dash and (i // dash) % 2:
            continue
        dx, dy = x2 - x1, y2 - y1
        L = max(1e-9, (dx * dx + dy * dy) ** 0.5)
        nx, ny = -dy / L * width / 2, dx / L * width / 2
        _fill(img, _poly_mask(img.shape[0], img.shape[1],
                              [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)]), rgb, alpha)


def _rect_outline(img, x0, y0, x1, y1, rgb, th=None):
    h, w = img.shape[:2]
    th = th or max(1, h // 100)
    X0, X1 = int(max(0, x0 * w)), int(min(w, x1 * w))
    Y0, Y1 = int(max(0, y0 * h)), int(min(h, y1 * h))
    if X1 <= X0 or Y1 <= Y0:
        return
    c = np.asarray(rgb, float)
    img[Y0:Y0 + th, X0:X1, :3] = c; img[max(Y0, Y1 - th):Y1, X0:X1, :3] = c
    img[Y0:Y1, X0:X0 + th, :3] = c; img[Y0:Y1, max(X0, X1 - th):X1, :3] = c


def _blur(a, k=3):
    """Separable box blur (k passes of a 3-tap filter), numpy only."""
    for _ in range(k):
        a = (np.roll(a, 1, 0) + a + np.roll(a, -1, 0)) / 3
        a = (np.roll(a, 1, 1) + a + np.roll(a, -1, 1)) / 3
    return a


# ----------------------------------------------------------------------------- road scene model
VP_Y = 0.42                          # horizon (normalised y)
LANES_X = [-0.30, 0.25, 0.75, 1.30]  # lane boundaries at the bottom edge: left solid, ego lane, right solid
CARS = ((0.5, 0.30, "#C0392B"), (1.02, 0.42, "#2E86AB"), (-0.02, 0.22, "#DDDDDD"))   # kept for compatibility


class Road:
    """Geometry shared by the road image and every overlay drawn on it (same seed -> same scene)."""

    def __init__(self, seed=0, bend=0.0, traffic="cars", vp_x=0.5):
        self.seed, self.bend, self.vp_x = seed, bend, vp_x
        rng = np.random.default_rng(seed)
        self.vehicles = []
        if traffic == "none":
            return
        specs = [(0.5, 0.30, "#C0392B", "car"), (1.02, 0.42, "#2E86AB", "car"), (-0.02, 0.22, "#DDDDDD", "car")]
        if traffic == "vn":    # Vietnamese traffic: motorbikes on both sides, a bus
            specs = [(0.5, 0.36, "#2E86AB", "car"), (0.28, 0.62, "#333333", "moto"), (0.78, 0.55, "#7B3F99", "moto"),
                     (0.95, 0.30, "#F2F2F2", "bus"), (0.05, 0.45, "#444444", "moto"), (0.62, 0.78, "#B03A2E", "moto")]
        for lane_c, t, col, kind in specs:
            self.vehicles.append(dict(xb=lane_c + rng.uniform(-0.03, 0.03), t=t, color=col, kind=kind))
        self.vehicles.sort(key=lambda v: v["t"])          # far first (painter's order)

    def y(self, t):
        return VP_Y + (1 - VP_Y) * t

    def x(self, xb, t):
        return self.vp_x + (xb - self.vp_x) * t + self.bend * (1 - t) ** 2.2 * 0.9

    def curve(self, xb, t0=0.03, t1=1.0, n=40):
        ts = np.linspace(t0, t1, n)
        return [(self.x(xb, t), self.y(t)) for t in ts]

    def vehicle_box(self, v, aspect):
        """Screen box (x0, y0, x1, y1) of a vehicle's rear view."""
        t = v["t"]
        lane_w = (LANES_X[2] - LANES_X[1]) * t
        wf = {"car": 0.70, "moto": 0.22, "bus": 0.85}[v["kind"]]
        hf = {"car": 0.62, "moto": 1.25, "bus": 1.05}[v["kind"]]
        cw = wf * lane_w
        ch = hf * cw * aspect
        xc, yb = self.x(v["xb"], t), self.y(t)
        return xc - cw / 2, yb - ch, xc + cw / 2, yb


def road(h=180, w=320, seed=0, night=False, rain=False, bend=0.0, traffic="cars", geom=None):
    """Synthetic dash-cam frame: sky, horizon, trees, lamp posts, sidewalks, road with markings, vehicles."""
    g = geom or Road(seed, bend, traffic)
    rng = np.random.default_rng(seed + 101)
    aspect = w / h
    yy = np.linspace(0, 1, h)[:, None]
    img = np.ones((h, w, 4))
    if night:
        top, bot = np.array([0.02, 0.03, 0.09]), np.array([0.10, 0.12, 0.22])
    elif rain:
        top, bot = np.array([0.45, 0.50, 0.56]), np.array([0.66, 0.69, 0.72])
    else:
        top, bot = np.array([0.18, 0.40, 0.74]), np.array([0.74, 0.85, 0.94])
    tt = np.clip(yy / VP_Y, 0, 1)
    img[..., :3] = np.broadcast_to((top * (1 - tt) + bot * tt)[:, None, :], (h, w, 3))
    if not night and not rain:                     # soft sun glow
        _circle(img, 0.82, 0.10, 0.16, [1.0, 0.98, 0.90], 0.18)
        _circle(img, 0.82, 0.10, 0.06, [1.0, 0.99, 0.94], 0.35)
    # distant hills and buildings
    hills = [(0, VP_Y)] + [(x, VP_Y - 0.03 - 0.025 * np.sin(x * 9 + seed)) for x in np.linspace(0, 1, 30)] + [(1, VP_Y)]
    _fill(img, _poly_mask(h, w, hills), [0.42, 0.52, 0.48] if not night else [0.06, 0.07, 0.10])
    for _ in range(10):
        x0 = rng.uniform(0, 0.95); bw = rng.uniform(0.03, 0.09); bh = rng.uniform(0.04, 0.14)
        if abs(x0 + bw / 2 - g.x(0.5, 0.0)) < 0.06:
            continue
        gcol = rng.uniform(0.45, 0.68)
        col = [gcol * 0.92, gcol * 0.95, gcol] if not night else [0.10, 0.10, 0.14]
        _fill(img, _poly_mask(h, w, [(x0, VP_Y), (x0 + bw, VP_Y), (x0 + bw, VP_Y - bh), (x0, VP_Y - bh)]), col)
        for wy in np.arange(VP_Y - bh + 0.015, VP_Y - 0.01, 0.025):      # windows
            for wx in np.arange(x0 + 0.008, x0 + bw - 0.008, 0.018):
                lit = night and rng.random() < 0.5
                _fill(img, _poly_mask(h, w, [(wx, wy), (wx + 0.007, wy), (wx + 0.007, wy + 0.008), (wx, wy + 0.008)]),
                      [1.0, 0.85, 0.45] if lit else ([0.30, 0.36, 0.44] if not night else [0.08, 0.08, 0.10]))
    # ground and verges
    _fill(img, np.broadcast_to(yy > VP_Y, (h, w)), [0.36, 0.47, 0.30] if not night else [0.05, 0.07, 0.05])
    # sidewalks (light band just outside the outer lines)
    for xb_in, xb_out in ((LANES_X[0], LANES_X[0] - 0.22), (LANES_X[3], LANES_X[3] + 0.22)):
        poly = g.curve(xb_in) + g.curve(xb_out)[::-1]
        _fill(img, _poly_mask(h, w, poly), [0.70, 0.69, 0.66] if not night else [0.16, 0.16, 0.17])
    # road surface with a slight distance gradient
    road_poly = g.curve(LANES_X[0] - 0.02) + g.curve(LANES_X[3] + 0.02)[::-1]
    m_road = _poly_mask(h, w, road_poly)
    base = np.array([0.30, 0.31, 0.33]) if not night else np.array([0.10, 0.10, 0.12])
    shade = 1.0 + 0.25 * (1 - (yy - VP_Y) / (1 - VP_Y)).clip(0, 1)
    img[m_road, :3] = (base * np.broadcast_to(shade, (h, w))[..., None])[m_road].clip(0, 1)
    # trees and lamp posts along both verges (near ones bigger)
    for side in (-1, 1):
        for t in (0.12, 0.2, 0.32, 0.5, 0.8):
            xb = (LANES_X[0] - 0.45) if side < 0 else (LANES_X[3] + 0.45)
            x, yb = g.x(xb, t), g.y(t)
            if not (-0.1 < x < 1.1):
                continue
            r = 0.05 * t + 0.01
            trunk = [(x - r * 0.12, yb), (x + r * 0.12, yb), (x + r * 0.12, yb - r * 2.2), (x - r * 0.12, yb - r * 2.2)]
            _fill(img, _poly_mask(h, w, trunk), [0.35, 0.25, 0.18] if not night else [0.06, 0.05, 0.04])
            for dx_, dy_, rr in ((0, -2.6, 1.0), (-0.6, -2.2, 0.75), (0.6, -2.2, 0.75)):
                _circle(img, x + dx_ * r, yb + dy_ * r * aspect, r * rr, [0.22, 0.45, 0.22] if not night else [0.04, 0.08, 0.05],
                        aspect=aspect)
        for t in (0.16, 0.42, 0.9):
            xb = (LANES_X[0] - 0.12) if side < 0 else (LANES_X[3] + 0.12)
            x, yb = g.x(xb, t), g.y(t)
            ph = 0.55 * t * aspect
            _polyline(img, [(x, yb), (x, yb - ph)], 0.004 * t + 0.0015, [0.45, 0.46, 0.48])
            _polyline(img, [(x, yb - ph), (x - side * 0.05 * t, yb - ph * 1.02)], 0.004 * t + 0.0015, [0.45, 0.46, 0.48])
            if night:
                _circle(img, x - side * 0.05 * t, yb - ph, 0.02 * t + 0.006, [1.0, 0.86, 0.55], 0.55, aspect=aspect)
    # lane markings: solid outer lines, dashed inner lines (dashes spaced in perspective)
    for i, xb in enumerate(LANES_X):
        if i in (0, len(LANES_X) - 1):
            _polyline(img, g.curve(xb), 0.006, [0.93, 0.93, 0.90])
        else:
            for d in np.arange(0.0, 60.0, 6.0):           # metres ahead, 3 m dashes every 6 m
                t0, t1 = 8 / (8 + d + 3), 8 / (8 + d)
                _polyline(img, [(g.x(xb, t0), g.y(t0)), (g.x(xb, t1), g.y(t1))], 0.012 * t1 + 0.002, [0.95, 0.95, 0.92])
    # vehicles, far to near, with contact shadows
    for v in g.vehicles:
        x0, y0, x1, y1 = g.vehicle_box(v, aspect)
        cw = x1 - x0
        _fill(img, _poly_mask(h, w, [(x0 - 0.1 * cw, y1), (x1 + 0.1 * cw, y1), (x1, y1 + 0.03 * cw * aspect),
                                     (x0, y1 + 0.03 * cw * aspect)]), [0.05, 0.05, 0.06], 0.55)
        col = _hex(v["color"])
        if v["kind"] == "moto":
            wheel = [(x0 + 0.3 * cw, y1), (x1 - 0.3 * cw, y1), (x1 - 0.3 * cw, y1 - 0.25 * (y1 - y0)), (x0 + 0.3 * cw, y1 - 0.25 * (y1 - y0))]
            _fill(img, _poly_mask(h, w, wheel), [0.08, 0.08, 0.08])
            body = [(x0 + 0.1 * cw, y1 - 0.2 * (y1 - y0)), (x1 - 0.1 * cw, y1 - 0.2 * (y1 - y0)),
                    (x1 - 0.2 * cw, y0 + 0.35 * (y1 - y0)), (x0 + 0.2 * cw, y0 + 0.35 * (y1 - y0))]
            _fill(img, _poly_mask(h, w, body), col)
            _circle(img, (x0 + x1) / 2, y0 + 0.17 * (y1 - y0), 0.22 * cw, [0.9, 0.75, 0.2], aspect=aspect)
            _fill(img, _poly_mask(h, w, [(x0 + 0.38 * cw, y1 - 0.3 * (y1 - y0)), (x0 + 0.62 * cw, y1 - 0.3 * (y1 - y0)),
                                         (x0 + 0.62 * cw, y1 - 0.24 * (y1 - y0)), (x0 + 0.38 * cw, y1 - 0.24 * (y1 - y0))]),
                  [1.0, 0.2, 0.15])
            continue
        hh = y1 - y0
        body = [(x0, y1 - 0.12 * hh), (x1, y1 - 0.12 * hh), (x1, y0 + 0.42 * hh), (x0, y0 + 0.42 * hh)]
        roof = [(x0 + 0.12 * cw, y0 + 0.42 * hh), (x1 - 0.12 * cw, y0 + 0.42 * hh), (x1 - 0.2 * cw, y0), (x0 + 0.2 * cw, y0)]
        if v["kind"] == "bus":
            body = [(x0, y1 - 0.08 * hh), (x1, y1 - 0.08 * hh), (x1, y0), (x0, y0)]
            roof = None
        _fill(img, _poly_mask(h, w, body), col)
        _fill(img, _poly_mask(h, w, [(x0 + 0.04 * cw, y1), (x1 - 0.04 * cw, y1), (x1 - 0.04 * cw, y1 - 0.14 * hh),
                                     (x0 + 0.04 * cw, y1 - 0.14 * hh)]), [0.08, 0.08, 0.09])                 # bumper/tyres
        if roof:
            _fill(img, _poly_mask(h, w, roof), [c * 0.85 for c in col])
            win = [(x0 + 0.2 * cw, y0 + 0.40 * hh), (x1 - 0.2 * cw, y0 + 0.40 * hh), (x1 - 0.25 * cw, y0 + 0.08 * hh),
                   (x0 + 0.25 * cw, y0 + 0.08 * hh)]
            _fill(img, _poly_mask(h, w, win), [0.12, 0.16, 0.20])
        else:
            for k in range(4):
                wx0 = x0 + (0.08 + 0.22 * k) * cw
                _fill(img, _poly_mask(h, w, [(wx0, y0 + 0.1 * hh), (wx0 + 0.18 * cw, y0 + 0.1 * hh), (wx0 + 0.18 * cw, y0 + 0.4 * hh),
                                             (wx0, y0 + 0.4 * hh)]), [0.15, 0.2, 0.25])
        for sx in (0.06, 0.78):     # tail lights
            lamp = [(x0 + sx * cw, y0 + 0.52 * hh), (x0 + (sx + 0.16) * cw, y0 + 0.52 * hh),
                    (x0 + (sx + 0.16) * cw, y0 + 0.64 * hh), (x0 + sx * cw, y0 + 0.64 * hh)]
            _fill(img, _poly_mask(h, w, lamp), [1.0, 0.22, 0.18])
            if night:
                _circle(img, x0 + (sx + 0.08) * cw, y0 + 0.58 * hh, 0.12 * cw, [1.0, 0.25, 0.2], 0.35, aspect=aspect)
    if rain:      # streaks + wet darkening
        img[..., :3] *= 0.9
        for _ in range(140):
            x = rng.uniform(0, 1); y = rng.uniform(0, 1); L = rng.uniform(0.03, 0.07)
            _polyline(img, [(x, y), (x - 0.01, y + L)], 0.0015, [0.85, 0.88, 0.92], 0.35)
    img[..., :3] = np.clip(img[..., :3] + rng.normal(0, 0.012, (h, w, 1)), 0, 1)
    return img


# ----------------------------------------------------------------------------- feature-like textures
def heatmap(h=64, w=96, seed=0, cmap="viridis", blobs=7, base="#F3F6FA", alpha=0.85):
    """Smooth feature-activation texture (sum of Gaussians) mapped through a colormap, blended on a pale base."""
    import matplotlib
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    f = np.zeros((h, w))
    for _ in range(blobs):
        cx, cy = rng.uniform(0, w), rng.uniform(h * 0.35, h)
        sx, sy = rng.uniform(w * 0.05, w * 0.2), rng.uniform(h * 0.05, h * 0.2)
        f += rng.uniform(0.4, 1.0) * np.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    f = (f - f.min()) / (np.ptp(f) + 1e-9)
    return _colorize(f, cmap, base, alpha)


def _colorize(f, cmap, base, alpha):
    import matplotlib
    rgba = matplotlib.colormaps[cmap](f)
    out = _canvas(f.shape[0], f.shape[1], _hex(base))
    out[..., :3] = out[..., :3] * (1 - alpha * f[..., None]) + rgba[..., :3] * alpha * f[..., None]
    return out


def features(img, stride=8, cmap="viridis", mode="edges", base="#F3F6FA", alpha=0.9):
    """Feature-map-looking texture computed FROM an image: edge energy (mode 'edges') or a smooth activation
    of edges + bright/red regions (mode 'activation'), pooled by `stride` like a CNN level C_stride."""
    rgb = img[..., :3]
    g = rgb @ np.array([0.299, 0.587, 0.114])
    gx = np.roll(g, -1, 1) - np.roll(g, 1, 1)
    gy = np.roll(g, -1, 0) - np.roll(g, 1, 0)
    e = np.hypot(gx, gy)
    e[:, :1] = e[:, -1:] = 0; e[:1] = e[-1:] = 0
    if mode == "activation":
        red = np.clip(rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2]), 0, 1)
        bright = np.clip(g - 0.75, 0, 1) * 3
        e = 0.6 * _blur(e, 2) + 0.8 * red + 0.6 * bright
    s = max(1, int(stride // 2))
    H, W = (e.shape[0] // s) * s, (e.shape[1] // s) * s
    f = e[:H, :W].reshape(H // s, s, W // s, s).mean(axis=(1, 3))
    f = _blur(f, 1 + int(np.log2(max(stride, 2))) // 2)
    f = np.clip(f / (np.percentile(f, 99) + 1e-9), 0, 1) ** 0.8
    return _colorize(f, cmap, base, alpha)


def flat(h=8, w=8, color="#EEF3F9"):
    return _canvas(h, w, _hex(color))


def bev_grid(h=96, w=96, cells=8, color="#F6D1B8", line="#B07850"):
    img = _canvas(h, w, _hex(color))
    for k in range(cells + 1):
        r = min(h - 1, int(k * h / cells)); c = min(w - 1, int(k * w / cells))
        img[r, :, :3] = _hex(line); img[:, c, :3] = _hex(line)
    return img


def boxes_only(h=64, w=96, base="#F3F6FA", color="#E0302E", seed=0, n=3):
    """Pale plate with a few red rectangles: a detection-head output map (YOLOP / HybridNets style)."""
    rng = np.random.default_rng(seed)
    img = _canvas(h, w, _hex(base))
    for _ in range(n):
        bw, bh = rng.uniform(0.15, 0.35), rng.uniform(0.15, 0.3)
        x0, y0 = rng.uniform(0.05, 0.95 - bw), rng.uniform(0.1, 0.9 - bh)
        _rect_outline(img, x0, y0, x0 + bw, y0 + bh, _hex(color), max(1, h // 40))
    return img


# ----------------------------------------------------------------------------- prediction overlays
LANE_COLORS = ["#FFD400", "#00B4FF", "#00E676", "#FF4FA3"]


def overlay(img, kind, color=None, seed=0, alpha=0.65, geom=None):
    """Draw a prediction overlay on a road image.
    kinds: lanes (ego boundaries), all_lanes, drivable, boxes, boxes3d, lane_points, row_anchors,
           anchor_lines (LaneATT), lane_priors (CLRNet)."""
    g = geom or Road(seed)
    h, w = img.shape[:2]
    aspect = w / h
    img = img.copy()
    if kind == "drivable":
        poly = g.curve(LANES_X[1], 0.05) + g.curve(LANES_X[2], 0.05)[::-1]
        _fill(img, _poly_mask(h, w, poly), _hex(color or "#3CB44B"), alpha)
    elif kind in ("lanes", "all_lanes"):
        idx = (1, 2) if kind == "lanes" else range(len(LANES_X))
        for k, i in enumerate(idx):
            col = color or ("#00B4FF" if kind == "lanes" else LANE_COLORS[i % 4])
            _polyline(img, g.curve(LANES_X[i], 0.06), 0.012, _hex(col), 0.95)
    elif kind == "lane_points":
        for i in range(len(LANES_X)):
            for t in np.linspace(0.08, 1.0, 14):
                x, y = g.x(LANES_X[i], t), g.y(t)
                if 0 <= x <= 1:
                    _circle(img, x, y, 0.006 + 0.01 * t, _hex(LANE_COLORS[i % 4]), 0.95, aspect=aspect)
    elif kind == "row_anchors":     # UFLD: rows sampled on the lower image, lanes as cell picks per row
        rows = np.linspace(VP_Y + 0.06, 0.98, 12)
        for y in rows:
            _polyline(img, [(0.0, y), (1.0, y)], 0.0035, [1, 1, 1], 0.45)
            t = (y - VP_Y) / (1 - VP_Y)
            for i in (1, 2):
                x = g.x(LANES_X[i], t)
                cw = 0.025
                _fill(img, _poly_mask(h, w, [(x - cw, y - 0.012), (x + cw, y - 0.012), (x + cw, y + 0.012), (x - cw, y + 0.012)]),
                      _hex(LANE_COLORS[i]), 0.9)
    elif kind == "anchor_lines":    # LaneATT: straight line anchors from the image borders
        for k, (ox, oy) in enumerate([(0.0, 0.78), (0.0, 0.95), (0.2, 1.0), (0.4, 1.0), (0.6, 1.0), (0.8, 1.0), (1.0, 0.95), (1.0, 0.78)]):
            vx = g.x(0.5, 0.0)
            col, a, wd = ([1, 1, 1], 0.5, 0.004) if k != 3 else (_hex(color or "#FF8C00"), 0.95, 0.008)
            _polyline(img, [(ox, oy), (ox + (vx - ox) * 0.85, oy + (VP_Y - oy) * 0.85)], wd, col, a)
    elif kind == "lane_priors":     # CLRNet: fan of priors from the bottom edge
        rng = np.random.default_rng(seed + 7)
        for k in range(14):
            sx = rng.uniform(-0.1, 1.1); ang_target = g.x(0.5, 0.0) + rng.uniform(-0.25, 0.25)
            col = _hex(LANE_COLORS[k % 4])
            _polyline(img, [(sx, 1.0), (sx + (ang_target - sx) * 0.8, 1.0 + (VP_Y - 1.0) * 0.8)], 0.004, col, 0.6)
    elif kind in ("boxes", "boxes3d"):
        col = _hex(color or ("#FF2D2D" if kind == "boxes" else "#FFD400"))
        for v in g.vehicles:
            x0, y0, x1, y1 = g.vehicle_box(v, aspect)
            px, py = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
            if kind == "boxes":
                _rect_outline(img, x0 - px, y0 - py, x1 + px, y1 + py, col)
            else:   # front face = rear of the car, back face shrunk toward the vanishing point
                vx, vy = g.x(0.5, 0.0), VP_Y
                k = 0.16
                b = [(x0 + (vx - x0) * k, y0 + (vy - y0) * k), (x1 + (vx - x1) * k, y0 + (vy - y0) * k),
                     (x1 + (vx - x1) * k, y1 + (vy - y1) * k), (x0 + (vx - x0) * k, y1 + (vy - y1) * k)]
                f = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                wd = 0.004
                for P in (f, b):
                    _polyline(img, P + [P[0]], wd, col, 0.95)
                for p, q in zip(f, b):
                    _polyline(img, [p, q], wd, col, 0.95)
    return img


def load_image(path, max_side=640):
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    return np.asarray(im).astype(float) / 255.0


def make(spec, default_aspect=(180, 320)):
    """Build a texture from a node's "texture" spec (string or dict)."""
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = {"type": spec}
    t = spec.get("type", "flat")
    h, w = spec.get("res", default_aspect)
    seed = spec.get("seed", 0)
    geom = Road(seed, spec.get("bend", 0.0), spec.get("traffic", "cars"))
    if t == "image":
        img = load_image(spec["path"])
    elif t == "road":
        img = road(h, w, seed, spec.get("night", False), spec.get("rain", False), geom=geom)
    elif t == "features":      # computed from a source texture (default: the same road scene)
        src = make(spec.get("of", {"type": "road", "seed": seed, "bend": spec.get("bend", 0.0),
                                   "traffic": spec.get("traffic", "cars")}), default_aspect)
        img = features(src, spec.get("stride", 8), spec.get("cmap", "viridis"), spec.get("mode", "edges"),
                       spec.get("base", "#F3F6FA"))
    elif t == "heatmap":
        img = heatmap(h // 2, w // 2, seed, spec.get("cmap", "viridis"), base=spec.get("base", "#F3F6FA"))
    elif t == "boxes":
        img = boxes_only(h // 2, w // 2, spec.get("base", "#F3F6FA"), spec.get("color", "#E0302E"), seed, spec.get("n", 3))
    elif t == "bev":
        img = bev_grid(h // 2, h // 2, spec.get("cells", 8))
    elif t == "bev_scene":
        img = bev_scene(160, 160, seed, spec.get("cells", 10), spec.get("objects", 6), spec.get("lanes", True))
    elif t == "lidar":
        img = lidar(200, 200, seed, spec.get("base", "#F4F6FA"), spec.get("color", "#3A6FB0"), spec.get("density", 1.0),
                    spec.get("size", 2), spec.get("objects", 5), spec.get("object_color", "#D1495B"))
    elif t == "attention":
        img = attention(spec.get("n", 12), seed, spec.get("cmap", "Blues"))
    else:
        img = flat(8, 8, spec.get("color", "#EEF3F9"))
    for ov in spec.get("overlays", []):
        if isinstance(ov, str):
            ov = {"kind": ov}
        img = overlay(img, ov["kind"], ov.get("color"), seed, geom=geom)
    return img


# ----------------------------------------------------------------------------- BEV / attention textures
def bev_scene(h=160, w=160, seed=0, cells=10, objects=6, lanes=True, base="#EAF1FA", line="#B8C7DB"):
    """Bird's-eye-view map: grid, lane lines, ego car (centre bottom) and object boxes (top view)."""
    rng = np.random.default_rng(seed)
    img = _canvas(h, w, _hex(base))
    for k in range(cells + 1):
        r_ = min(h - 1, int(k * h / cells)); c_ = min(w - 1, int(k * w / cells))
        img[r_, :, :3] = _hex(line); img[:, c_, :3] = _hex(line)
    if lanes:
        for xl in (0.2, 0.4, 0.6, 0.8):
            _polyline(img, [(xl, 0.0), (xl, 1.0)], 0.008, _hex("#F2B134") if xl in (0.4, 0.6) else [1, 1, 1], 0.9,
                      dash=None if xl in (0.2, 0.8) else 2)
    for _ in range(objects):
        cx = rng.choice([0.3, 0.5, 0.7]) + rng.uniform(-0.02, 0.02); cy = rng.uniform(0.05, 0.7)
        _fill(img, _poly_mask(h, w, [(cx - 0.05, cy - 0.08), (cx + 0.05, cy - 0.08), (cx + 0.05, cy + 0.08), (cx - 0.05, cy + 0.08)]),
              _hex(rng.choice(["#2E86AB", "#E4572E", "#76B041", "#7B3F99"])), 0.9)
    _fill(img, _poly_mask(h, w, [(0.45, 0.80), (0.55, 0.80), (0.55, 0.96), (0.45, 0.96)]), _hex("#F94FA0"))
    return img


def lidar(h=160, w=160, seed=0, base="#F4F6FA", color="#3A6FB0", density=1.0, size=2, objects=5,
          object_color="#D1495B"):
    """Top-view LiDAR-like point rings (procedural). `size` = point radius in texture pixels, `density` scales the
    number of points per ring."""
    rng = np.random.default_rng(seed)
    img = _canvas(h, w, _hex(base))
    cx, cy = 0.5, 0.55
    s_ = max(1, int(size))

    def dot(x, y, c):
        if 0 < x < 1 and 0 < y < 1:
            r, q = int(y * h), int(x * w)
            img[max(0, r - s_ // 2):r + (s_ + 1) // 2, max(0, q - s_ // 2):q + (s_ + 1) // 2, :3] = c
    pc, oc = _hex(color), _hex(object_color)
    for r in np.linspace(0.08, 0.7, 11):
        for a in np.linspace(0, 2 * np.pi, int((120 * r + 20) * density), endpoint=False):
            rr = r * (1 + rng.normal(0, 0.01))
            dot(cx + rr * np.cos(a), cy + rr * np.sin(a) * 0.9, pc)
    for _ in range(objects):     # object clusters
        ox, oy = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        for x, y in rng.normal(0, 0.015, (int(60 * density), 2)) + (ox, oy):
            dot(x, y, oc)
    return img


def attention(n=12, seed=0, cmap="Blues", base="#FFFFFF"):
    """n x n attention-like matrix: diagonal band + a few strong off-diagonal links, rows soft-maxed."""
    rng = np.random.default_rng(seed)
    i, j = np.mgrid[0:n, 0:n]
    a = np.exp(-((i - j) ** 2) / (2 * 1.5 ** 2)) + 0.15 * rng.random((n, n))
    for _ in range(n // 3):
        a[rng.integers(n), rng.integers(n)] += 1.2
    a = np.exp(a * 2); a /= a.sum(1, keepdims=True)
    a = (a - a.min()) / (np.ptp(a) + 1e-9)
    img = _colorize(a, cmap, base, 1.0)
    return np.kron(img, np.ones((8, 8, 1)))       # crisp cells when scaled up
