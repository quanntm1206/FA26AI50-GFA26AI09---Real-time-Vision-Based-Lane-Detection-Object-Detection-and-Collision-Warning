"""Render a Canvas with matplotlib at an exact print width and save PDF/SVG/PNG + layout.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch, Circle, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from matplotlib.font_manager import FontProperties

from . import style


def _draw(ax, cv, font):
    artists = []
    for it in sorted(cv.items, key=lambda i: i["z"]):
        t = it["t"]
        if t == "poly":
            a = Polygon(it["pts"], closed=True, fc=it["fc"] if it["fc"] else "none",
                        ec=it["ec"] if it["ec"] else "none", lw=it["lw"], alpha=it["alpha"],
                        ls=it["ls"], joinstyle="round", zorder=it["z"])
            ax.add_patch(a)
        elif t == "line":
            a, = ax.plot([p[0] for p in it["pts"]], [p[1] for p in it["pts"]], color=it["color"],
                         lw=it["lw"], ls=it["ls"], alpha=it["alpha"], zorder=it["z"],
                         solid_capstyle="round")
        elif t == "arrow":
            a = FancyArrowPatch(it["p"], it["q"], arrowstyle="-|>" if it["head"] else "-",
                                mutation_scale=6.5, lw=it["lw"], color=it["color"], ls=it["ls"],
                                connectionstyle=f"arc3,rad={it['rad']}", shrinkA=it["shrink"],
                                shrinkB=it["shrink"], zorder=it["z"], joinstyle="miter")
            ax.add_patch(a)
        elif t == "circle":
            a = Circle(it["c"], it["r"], fc=it["fc"], ec=it["ec"] or "none", lw=it["lw"], zorder=it["z"])
            ax.add_patch(a)
        elif t == "image":
            (ox, oy), (ux, uy), (vx, vy) = it["o"], it["u"], it["v"]
            tr = Affine2D.from_values(ux, uy, vx, vy, ox, oy) + ax.transData
            a = ax.imshow(it["arr"], extent=(0, 1, 0, 1), origin="upper", transform=tr, zorder=it["z"],
                          alpha=it["alpha"], interpolation="bilinear", aspect="auto")
            quad = [(ox, oy), (ox + ux, oy + uy), (ox + ux + vx, oy + uy + vy), (ox + vx, oy + vy)]
            clip = Polygon(quad, closed=True, transform=ax.transData, fc="none", ec="none")
            a.set_clip_path(clip)
            if it["outline"]:
                ax.add_patch(Polygon(quad, closed=True, fc="none", ec=it["outline"], lw=it["lw"],
                                     zorder=it["z"] + 0.01, joinstyle="round"))
        elif t == "rbox":
            from matplotlib.patches import FancyBboxPatch
            a = FancyBboxPatch((it["x"], it["y"]), it["w"], it["h"],
                               boxstyle=f"round,pad=0,rounding_size={it['r']}", fc=it["fc"] or "none",
                               ec=it["ec"] or "none", lw=it["lw"], ls=it["ls"], zorder=it["z"], alpha=it["alpha"])
            ax.add_patch(a)
        elif t == "parrow":
            from matplotlib.path import Path
            a = FancyArrowPatch(path=Path(it["pts"]), arrowstyle="-|>" if it["head"] else "-", mutation_scale=6.5,
                                lw=it["lw"], color=it["color"], ls=it["ls"], zorder=it["z"], joinstyle="miter",
                                capstyle="butt")
            ax.add_patch(a)
        elif t == "text":
            a = ax.text(it["x"], it["y"], it["s"], fontsize=it["size"], color=it["color"], ha=it["ha"],
                        va=it["va"], zorder=it["z"], fontweight="bold" if it["bold"] else "normal",
                        fontstyle="italic" if it["italic"] else "normal", rotation=it["rotation"],
                        linespacing=1.15, multialignment="center")
            if it["halo"]:
                a.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        elif t == "plane_text":
            continue  # drawn after scaling (needs data units per pt)
        artists.append((it, a))
    return artists


def _plane_texts(ax, cv, font, unit_per_pt):
    for it in cv.items:
        if it["t"] != "plane_text":
            continue
        tp = TextPath((0, 0), it["s"], size=1.0, prop=FontProperties(family=font))
        bb = tp.get_extents()
        k = it["size"] * unit_per_pt
        (ax_, ay_), (bx_, by_) = it["a"], it["b"]
        tr = Affine2D().translate(-bb.x0 - bb.width / 2, -bb.y0 - bb.height / 2)   # centre the text
        m = Affine2D.from_values(ax_ * k, ay_ * k, bx_ * k, by_ * k, it["x"], it["y"])
        path = (tr + m).transform_path(tp)
        ax.add_patch(PathPatch(path, fc=it["color"], ec="none", zorder=it["z"]))


def render(cv, stem, venue="cvpr-full", family="sans", width_in=None, margin_pt=3.0, max_aspect=1.4):
    """Fit the drawing to the venue width, save stem.{pdf,svg,png} and stem.layout.json."""
    font = style.apply_rc(family)
    W = width_in or style.VENUE_WIDTHS[venue]
    x0, y0, x1, y1 = cv.extent()
    fig = plt.figure(figsize=(W, W * 0.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    artists = _draw(ax, cv, font)
    # iterate: text extents (fixed pt) depend on the scale (inches per data unit)
    for _ in range(4):
        s = W / (x1 - x0)                       # inches per unit (provisional)
        H = max(0.5, s * (y1 - y0))
        fig.set_size_inches(W, H)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        fig.canvas.draw()
        inv = ax.transData.inverted()
        bx0, by0, bx1, by1 = cv.extent()
        for it, a in artists:
            if it["t"] == "text":
                e = inv.transform(a.get_window_extent())
                bx0, by0 = min(bx0, e[0][0]), min(by0, e[0][1])
                bx1, by1 = max(bx1, e[1][0]), max(by1, e[1][1])
        m = margin_pt / 72.0 / s
        nx0, ny0, nx1, ny1 = bx0 - m, by0 - m, bx1 + m, by1 + m
        if max(abs(nx0 - x0), abs(ny0 - y0), abs(nx1 - x1), abs(ny1 - y1)) < 1e-3 * (nx1 - nx0):
            break
        x0, y0, x1, y1 = nx0, ny0, nx1, ny1
    s = W / (x1 - x0)
    H = s * (y1 - y0)
    if H > max_aspect * W:
        print(f"WARNING: figure is tall ({H:.2f} in for {W:.2f} in width)")
    fig.set_size_inches(W, H)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    _plane_texts(ax, cv, font, unit_per_pt=1.0 / 72.0 / s)
    fig.canvas.draw()

    # layout for automatic checks (points, origin bottom-left)
    k = 72.0 / fig.dpi
    texts, blocks, arrows = [], [], []
    for it, a in artists:
        if it["t"] == "text" and it["s"].strip():
            e = a.get_window_extent()
            texts.append(dict(s=it["s"], size=it["size"], role=it["role"],
                              bbox=[e.x0 * k, e.y0 * k, e.x1 * k, e.y1 * k]))
        elif it["t"] == "arrow":
            path = a.get_path()          # FancyArrowPatch.get_path() is in data coordinates
            pts = ax.transData.transform(path.interpolated(40).vertices)
            arrows.append([[float(px) * k, float(py) * k] for px, py in pts])
        elif it["t"] == "parrow":
            pts_d = []
            P = it["pts"]
            for (x0_, y0_), (x1_, y1_) in zip(P, P[1:]):
                pts_d += [(x0_ + (x1_ - x0_) * u / 20, y0_ + (y1_ - y0_) * u / 20) for u in range(21)]
            pts = ax.transData.transform(pts_d)
            arrows.append([[float(px) * k, float(py) * k] for px, py in pts])
        elif it["t"] == "rbox" and it.get("tag"):
            e = a.get_window_extent()
            blocks.append(dict(tag=it["tag"], fc=it["fc"], bbox=[e.x0 * k, e.y0 * k, e.x1 * k, e.y1 * k]))
        elif it["t"] == "poly" and it.get("tag") == "flow":
            # flat isometric arrow: sample its centre line (first vertex -> tip) for the overlap check
            P = it["pts"]
            (ax0, ay0), tip = ((P[0][0] + P[-1][0]) / 2, (P[0][1] + P[-1][1]) / 2), P[3]
            line = [(ax0 + (tip[0] - ax0) * u / 40, ay0 + (tip[1] - ay0) * u / 40) for u in range(41)]
            pts = ax.transData.transform(line)
            arrows.append([[float(px) * k, float(py) * k] for px, py in pts])
        elif it["t"] == "poly" and it.get("tag"):
            e = a.get_window_extent()
            blocks.append(dict(tag=it["tag"], fc=it["fc"], bbox=[e.x0 * k, e.y0 * k, e.x1 * k, e.y1 * k]))
    layout = dict(venue=venue, width_in=W, height_in=H, font=font, texts=texts, blocks=blocks, arrows=arrows,
                  kinds={kd: style.color(kd) for kd in cv.kinds_used},
                  scale_in_per_unit=s, extent=[x0, y0, x1, y1])
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".svg")
    fig.savefig(stem + ".png", dpi=300)
    with open(stem + ".layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=1, ensure_ascii=False)
    plt.close(fig)
    print(f"saved {stem}.pdf/.svg/.png  ({W:.2f} x {H:.2f} in, font {font})")
    return layout


def grid_preview(cv, stem, **kw):
    """Debug render with a labelled 1-unit grid in data coordinates (PNG only, not for publication)."""
    import copy
    import math
    g = copy.copy(cv)
    g.items = list(cv.items)
    x0, y0, x1, y1 = cv.extent()
    for gx in range(math.floor(x0), math.ceil(x1) + 1):
        g.line([(gx, y0), (gx, y1)], "#FF000055", 0.25, z=50)
        g.text(gx, y1, str(gx), size=5, color="#CC0000", va="bottom", role="grid", z=51)
    for gy in range(math.floor(y0), math.ceil(y1) + 1):
        g.line([(x0, gy), (x1, gy)], "#0000FF55", 0.25, z=50)
        g.text(x0, gy, str(gy), size=5, color="#0000CC", ha="right", role="grid", z=51)
    lay = render(g, stem, **kw)
    for ext in (".pdf", ".svg", ".layout.json"):
        try:
            os.remove(stem + ext)
        except OSError:
            pass
    print("grid preview:", stem + ".png")
    return lay
