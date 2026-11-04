"""Procedural textures (pure numpy, deterministic) and image loading for slabs, screens and thumbnails.

Nothing here is AI-generated: scenes are drawn from simple geometry with a fixed seed. For a real paper,
prefer a real frame from your dataset via {"texture": "image", "path": "frame.jpg"} (blur faces/plates).

Every function returns an RGBA float array (H, W, 4) in [0, 1].
"""
import numpy as np


def _canvas(h, w, rgb):
    a = np.ones((h, w, 4))
    a[..., :3] = rgb
    return a


def _poly_mask(h, w, pts):
    """Boolean mask of a polygon given in normalised (x right, y down) coordinates."""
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
    img[mask, :3] = img[mask, :3] * (1 - alpha) + np.asarray(rgb) * alpha


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]


VP = (0.5, 0.42)           # vanishing point of the synthetic road (normalised)
CARS = ((0.5, 0.30, "#C0392B"), (1.02, 0.42, "#2E86AB"), (-0.02, 0.22, "#DDDDDD"))  # (lane centre at bottom, depth t, colour)
LANES_X = [-0.30, 0.25, 0.75, 1.30]   # lane boundaries at the bottom edge: left solid, ego lane, right solid


def road(h=180, w=320, seed=0, night=False):
    """Synthetic dash-cam frame: sky, horizon, road with dashed markings, a few cars."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h)[:, None]
    img = np.ones((h, w, 4))
    sky_top, sky_bot = (np.array([0.20, 0.42, 0.75]), np.array([0.70, 0.82, 0.93])) if not night else \
        (np.array([0.03, 0.05, 0.12]), np.array([0.12, 0.14, 0.25]))
    t = np.clip(yy / VP[1], 0, 1)
    img[..., :3] = (sky_top * (1 - t) + sky_bot * t)[:, None, :].repeat(w, 1) if False else \
        np.broadcast_to((sky_top * (1 - t) + sky_bot * t)[:, None, :], (h, w, 3))
    # ground / verges
    _fill(img, np.broadcast_to(yy > VP[1], (h, w)), [0.36, 0.45, 0.30] if not night else [0.07, 0.08, 0.07])
    # buildings / trees on the horizon
    for k in range(9):
        x0 = rng.uniform(0, 1); bw = rng.uniform(0.04, 0.12); bh = rng.uniform(0.03, 0.12)
        side = [(x0, VP[1]), (x0 + bw, VP[1]), (x0 + bw, VP[1] - bh), (x0, VP[1] - bh)]
        g = rng.uniform(0.35, 0.6)
        _fill(img, _poly_mask(h, w, side), [g * 0.9, g * 0.95, g] if not night else [0.1, 0.1, 0.13])
    # road surface
    road_poly = [(VP[0] - 0.012, VP[1]), (VP[0] + 0.012, VP[1]), (1.45, 1.0), (-0.45, 1.0)]
    _fill(img, _poly_mask(h, w, road_poly), [0.33, 0.34, 0.36] if not night else [0.12, 0.12, 0.14])
    # lane markings (dashed for inner, solid for outer)
    for i, xb in enumerate(LANES_X):
        solid = i in (0, len(LANES_X) - 1)
        n_seg = 1 if solid else 7
        for s in range(n_seg):
            t0, t1 = (0.0, 1.0) if solid else (s / n_seg, s / n_seg + 0.55 / n_seg)
            pts = []
            for tt, side_ in ((t0, -1), (t1, -1), (t1, 1), (t0, 1)):
                yv = VP[1] + (1 - VP[1]) * tt
                xv = VP[0] + (xb - VP[0]) * tt
                pts.append((xv + side_ * 0.006 * (0.2 + tt), yv))
            pts = [pts[0], pts[1], pts[2], pts[3]]
            _fill(img, _poly_mask(h, w, [pts[0], pts[1], pts[2], pts[3]]),
                  [0.95, 0.95, 0.92])
    # cars (rear views) at different depths
    for (lane_c, tt, col) in CARS:
        yv = VP[1] + (1 - VP[1]) * tt
        xv = VP[0] + (lane_c - VP[0]) * tt
        cw, ch = 0.16 * tt + 0.01, 0.10 * tt + 0.008
        body = [(xv - cw / 2, yv), (xv + cw / 2, yv), (xv + cw / 2, yv - ch), (xv - cw / 2, yv - ch)]
        _fill(img, _poly_mask(h, w, body), _hex(col))
        win = [(xv - cw * 0.35, yv - ch * 0.55), (xv + cw * 0.35, yv - ch * 0.55),
               (xv + cw * 0.3, yv - ch * 0.95), (xv - cw * 0.3, yv - ch * 0.95)]
        _fill(img, _poly_mask(h, w, win), [0.15, 0.18, 0.22])
        for sx in (-0.38, 0.38):
            lamp = [(xv + sx * cw - 0.01 * tt - 0.002, yv - ch * 0.25), (xv + sx * cw + 0.01 * tt + 0.002, yv - ch * 0.25),
                    (xv + sx * cw + 0.01 * tt + 0.002, yv - ch * 0.4), (xv + sx * cw - 0.01 * tt - 0.002, yv - ch * 0.4)]
            _fill(img, _poly_mask(h, w, lamp), [1.0, 0.25, 0.2])
    noise = rng.normal(0, 0.015, (h, w, 1))
    img[..., :3] = np.clip(img[..., :3] + noise, 0, 1)
    return img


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
    rgba = matplotlib.colormaps[cmap](f)
    out = _canvas(h, w, _hex(base))
    out[..., :3] = out[..., :3] * (1 - alpha * f[..., None]) + rgba[..., :3] * alpha * f[..., None]
    return out


def flat(h=8, w=8, color="#EEF3F9"):
    return _canvas(h, w, _hex(color))


def bev_grid(h=96, w=96, cells=8, color="#F6D1B8", line="#B07850"):
    img = _canvas(h, w, _hex(color))
    for k in range(cells + 1):
        r = min(h - 1, int(k * h / cells)); c = min(w - 1, int(k * w / cells))
        img[r, :, :3] = _hex(line); img[:, c, :3] = _hex(line)
    return img


def overlay(img, kind, color=None, seed=0, alpha=0.65):
    """Draw a prediction overlay on a road-like image: 'lanes', 'drivable', 'boxes'."""
    h, w = img.shape[:2]
    img = img.copy()
    if kind == "drivable":
        tt = 0.05
        poly = [(VP[0] + (LANES_X[1] - VP[0]) * tt, VP[1] + (1 - VP[1]) * tt), (VP[0] + (LANES_X[2] - VP[0]) * tt, VP[1] + (1 - VP[1]) * tt),
                (LANES_X[2], 1.0), (LANES_X[1], 1.0)]
        _fill(img, _poly_mask(h, w, poly), _hex(color or "#3CB44B"), alpha)
    elif kind == "lanes":
        for xb in LANES_X[1:3]:
            pts = [(VP[0] + (xb - VP[0]) * 0.08 - 0.004, VP[1] + (1 - VP[1]) * 0.08), (VP[0] + (xb - VP[0]) * 0.08 + 0.004, VP[1] + (1 - VP[1]) * 0.08),
                   (xb + 0.018, 1.0), (xb - 0.018, 1.0)]
            _fill(img, _poly_mask(h, w, pts), _hex(color or "#00B4FF"), 0.95)
    elif kind == "boxes":
        col = _hex(color or "#FF2D2D")
        for (lane_c, tt, _) in CARS:
            yv = VP[1] + (1 - VP[1]) * tt
            xv = VP[0] + (lane_c - VP[0]) * tt
            cw, ch = (0.16 * tt + 0.01) * 1.15, (0.10 * tt + 0.008) * 1.25
            x0, x1 = int((xv - cw / 2) * w), int((xv + cw / 2) * w)
            y0, y1 = int((yv - ch) * h), int(min(h - 1, yv * h + 1))
            th = max(1, h // 90)
            img[max(0, y0):y0 + th, max(0, x0):x1, :3] = col
            img[y1 - th:y1, max(0, x0):x1, :3] = col
            img[max(0, y0):y1, max(0, x0):max(0, x0) + th, :3] = col
            img[max(0, y0):y1, x1 - th:x1, :3] = col
    return img


def boxes_only(h=64, w=96, base="#F3F6FA", color="#E0302E", seed=0, n=3):
    """Pale plate with a few red rectangles: a detection-head output map (YOLOP / HybridNets style)."""
    rng = np.random.default_rng(seed)
    img = _canvas(h, w, _hex(base))
    th = max(1, h // 40)
    for _ in range(n):
        bw, bh = rng.uniform(0.15, 0.35) * w, rng.uniform(0.15, 0.3) * h
        x0, y0 = rng.uniform(0.05, 0.95 - bw / w) * w, rng.uniform(0.1, 0.9 - bh / h) * h
        x0, y0, x1, y1 = int(x0), int(y0), int(x0 + bw), int(y0 + bh)
        for (r0, r1, c0, c1) in ((y0, y0 + th, x0, x1), (y1 - th, y1, x0, x1), (y0, y1, x0, x0 + th), (y0, y1, x1 - th, x1)):
            img[r0:r1, c0:c1, :3] = _hex(color)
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
    if t == "image":
        img = load_image(spec["path"])
    elif t == "road":
        img = road(h, w, seed, spec.get("night", False))
    elif t == "heatmap":
        img = heatmap(h // 2, w // 2, seed, spec.get("cmap", "viridis"), base=spec.get("base", "#F3F6FA"))
    elif t == "boxes":
        img = boxes_only(h // 2, w // 2, spec.get("base", "#F3F6FA"), spec.get("color", "#E0302E"), seed, spec.get("n", 3))
    elif t == "bev":
        img = bev_grid(h // 2, h // 2, spec.get("cells", 8))
    else:
        img = flat(8, 8, spec.get("color", "#EEF3F9"))
    for ov in spec.get("overlays", []):
        if isinstance(ov, str):
            ov = {"kind": ov}
        img = overlay(img, ov["kind"], ov.get("color"), seed)
    return img
