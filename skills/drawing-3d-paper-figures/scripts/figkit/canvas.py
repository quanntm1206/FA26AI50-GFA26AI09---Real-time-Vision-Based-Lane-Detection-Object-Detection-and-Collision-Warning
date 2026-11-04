"""Backend-neutral drawing list.

Geometry code (blocks3d, iso, icons) only appends primitives here, in data units.
`export.render()` turns the list into a matplotlib figure sized to the venue width
(vector PDF/SVG + 300 dpi PNG) and `tikz.emit()` turns the same list into TikZ.
"""


class Canvas:
    def __init__(self):
        self.items = []
        self.kinds_used = []          # module colours used (for the colour checks)

    def _add(self, **kw):
        self.items.append(kw)
        return kw

    def poly(self, pts, fc, ec=None, lw=0.5, z=1.0, alpha=1.0, ls="-", tag=None):
        return self._add(t="poly", pts=[tuple(map(float, p)) for p in pts], fc=fc, ec=ec,
                         lw=lw, z=z, alpha=alpha, ls=ls, tag=tag)

    def line(self, pts, color, lw=0.8, z=4.0, ls="-", alpha=1.0):
        return self._add(t="line", pts=[tuple(map(float, p)) for p in pts], color=color,
                         lw=lw, z=z, ls=ls, alpha=alpha)

    def arrow(self, p, q, color, lw=0.8, rad=0.0, head=True, z=5.0, ls="-", shrink=1.0):
        return self._add(t="arrow", p=tuple(map(float, p)), q=tuple(map(float, q)), color=color,
                         lw=lw, rad=float(rad), head=head, z=z, ls=ls, shrink=shrink)

    def circle(self, c, r, fc, ec=None, lw=0.6, z=6.0):
        return self._add(t="circle", c=tuple(map(float, c)), r=float(r), fc=fc, ec=ec, lw=lw, z=z)

    def text(self, x, y, s, size=7.0, color="#222222", ha="center", va="center", z=10.0,
             bold=False, italic=False, halo=False, role="label", rotation=0.0):
        return self._add(t="text", x=float(x), y=float(y), s=str(s), size=float(size), color=color,
                         ha=ha, va=va, z=z, bold=bold, italic=italic, halo=halo, role=role,
                         rotation=float(rotation))

    def plane_text(self, x, y, s, a, b, size=6.0, color="#444444", z=3.0):
        """Text drawn as a vector outline on a tilted plane.
        a, b: screen vectors (per pt of text) of the text x-axis and y-axis."""
        return self._add(t="plane_text", x=float(x), y=float(y), s=str(s), a=tuple(a), b=tuple(b),
                         size=float(size), color=color, z=z)

    def image(self, arr, origin, u, v, z=1.5, alpha=1.0, outline=None, lw=0.5):
        """Raster texture mapped onto the parallelogram origin + s*u + t*v (s, t in [0, 1]);
        the image's top row lies along origin + v."""
        return self._add(t="image", arr=arr, o=tuple(map(float, origin)), u=tuple(map(float, u)),
                         v=tuple(map(float, v)), z=z, alpha=alpha, outline=outline, lw=lw)

    def rbox(self, x, y, w, h, fc, ec=None, lw=0.6, z=1.0, ls="-", r=0.12, tag=None, alpha=1.0):
        """Rounded rectangle (module box / panel)."""
        return self._add(t="rbox", x=float(x), y=float(y), w=float(w), h=float(h), fc=fc, ec=ec, lw=lw,
                         z=z, ls=ls, r=float(r), tag=tag, alpha=alpha)

    def path_arrow(self, pts, color, lw=0.8, z=5.0, ls="-", head=True):
        """Poly-line arrow through waypoints (orthogonal / elbow connectors)."""
        return self._add(t="parrow", pts=[tuple(map(float, p)) for p in pts], color=color, lw=lw, z=z,
                         ls=ls, head=head)

    def use_kind(self, kind):
        if kind not in self.kinds_used:
            self.kinds_used.append(kind)

    def extent(self):
        xs, ys = [], []
        for it in self.items:
            if it["t"] in ("poly", "line"):
                for x, y in it["pts"]:
                    xs.append(x); ys.append(y)
            elif it["t"] == "arrow":
                (px, py), (qx, qy) = it["p"], it["q"]
                xs += [px, qx]; ys += [py, qy]
                if it["rad"]:   # apex of the arc3 curve (quadratic Bezier, half the control offset)
                    mx, my = (px + qx) / 2, (py + qy) / 2
                    xs.append(mx + 0.5 * it["rad"] * (qy - py)); ys.append(my - 0.5 * it["rad"] * (qx - px))
            elif it["t"] == "parrow":
                for x, y in it["pts"]:
                    xs.append(x); ys.append(y)
            elif it["t"] == "image":
                (ox, oy), (ux, uy), (vx, vy) = it["o"], it["u"], it["v"]
                for px, py in ((ox, oy), (ox + ux, oy + uy), (ox + vx, oy + vy), (ox + ux + vx, oy + uy + vy)):
                    xs.append(px); ys.append(py)
            elif it["t"] == "rbox":
                xs += [it["x"], it["x"] + it["w"]]; ys += [it["y"], it["y"] + it["h"]]
            elif it["t"] == "circle":
                xs += [it["c"][0] - it["r"], it["c"][0] + it["r"]]
                ys += [it["c"][1] - it["r"], it["c"][1] + it["r"]]
            elif it["t"] in ("text", "plane_text"):
                xs.append(it["x"]); ys.append(it["y"])
        return min(xs), min(ys), max(xs), max(ys)
