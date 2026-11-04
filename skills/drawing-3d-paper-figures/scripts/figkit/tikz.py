"""Emit the same Canvas as a standalone TikZ document (fallback when LaTeX fonts must match).

The geometry is identical to the matplotlib output; only text is typeset by LaTeX.
Compile with:  pdflatex fig.tex   (never use PlotNeuralNet's tikzmake.sh: it deletes *.tex)
"""
import math
import os

from matplotlib.colors import to_hex

REPL = {"×": r"$\times$", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "≥": r"$\geq$", "≤": r"$\leq$",
        "⊕": r"$\oplus$", "⊗": r"$\otimes$", "°": r"$^\circ$", "~": r"$\sim$", "μ": r"$\mu$"}
ESC = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}


def _tex(s):
    """Escape text for LaTeX; $...$ math segments (mathtext) are passed through untouched."""
    out, in_math = [], False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif in_math:
            out.append(ch)
        else:
            out.append(REPL.get(ch) or ESC.get(ch) or ch)
    return "".join(out).replace("\n", r"\\")


def emit(cv, path, width_in, extent, family="sans"):
    x0, y0, x1, y1 = extent
    s = width_in * 2.54 / (x1 - x0)                  # cm per data unit
    colors = {}

    def col(c):
        if c is None:
            return None
        h = to_hex(c).lstrip("#").upper()
        colors.setdefault(h, f"c{h}")
        return colors[h]

    def pt(p):
        return f"({(p[0] - x0) * s:.3f},{(p[1] - y0) * s:.3f})"

    body = []
    n_img = 0
    stem = os.path.splitext(path)[0]
    for it in sorted(cv.items, key=lambda i: i["z"]):
        t = it["t"]
        if t == "image":   # texture: PNG next to the .tex, mapped onto the parallelogram with a cm transform
            from PIL import Image
            import numpy as np
            fn = f"{os.path.basename(stem)}_tex{n_img}.png"
            n_img += 1
            Image.fromarray((np.clip(it["arr"], 0, 1) * 255).astype("uint8")).save(os.path.join(os.path.dirname(path) or ".", fn))
            (ox, oy), (ux, uy), (vx, vy) = it["o"], it["u"], it["v"]
            body.append(rf"\begin{{scope}}[cm={{{ux * s:.4f},{uy * s:.4f},{vx * s:.4f},{vy * s:.4f},{pt((ox, oy))}}}]"
                        rf"\node[anchor=south west,inner sep=0,transform shape] at (0,0) "
                        rf"{{\includegraphics[width=1cm,height=1cm]{{{fn}}}}};\end{{scope}}")
            if it.get("outline"):
                quad = [(ox, oy), (ox + ux, oy + uy), (ox + ux + vx, oy + uy + vy), (ox + vx, oy + vy)]
                body.append(rf"\draw[{col(it['outline'])},line width={it['lw']:.2f}pt] " + " -- ".join(pt(p) for p in quad) + " -- cycle;")
            continue
        if t == "rbox":
            opts = [f"rounded corners={it['r'] * s:.3f}cm"]
            if it["fc"]:
                opts.append(f"fill={col(it['fc'])}")
            if it["ec"]:
                opts += [f"draw={col(it['ec'])}", f"line width={it['lw']:.2f}pt"]
                opts += {"--": ["dashed"], ":": ["dotted"]}.get(it["ls"], [])
            body.append(rf"\path[{','.join(opts)}] {pt((it['x'], it['y']))} rectangle {pt((it['x'] + it['w'], it['y'] + it['h']))};")
            continue
        if t == "parrow":
            head = "-{Stealth[length=3.2pt,width=2.6pt]}" if it["head"] else "-"
            dash = {"--": ",dashed", ":": ",dotted"}.get(it["ls"], "")
            body.append(rf"\draw[{head},{col(it['color'])},line width={it['lw']:.2f}pt{dash}] " + " -- ".join(pt(p) for p in it["pts"]) + ";")
            continue
        if t == "poly":
            opts = []
            if it["fc"]:
                opts.append(f"fill={col(it['fc'])}")
                if it["alpha"] < 1:
                    opts.append(f"fill opacity={it['alpha']:.2f}")
            if it["ec"] and it["lw"] > 0:
                opts += [f"draw={col(it['ec'])}", f"line width={it['lw']:.2f}pt", "line join=round"]
                if it["ls"] == "--":
                    opts.append("dashed")
            if opts:
                body.append(rf"\path[{','.join(opts)}] " + " -- ".join(pt(p) for p in it["pts"]) + " -- cycle;")
        elif t == "line":
            body.append(rf"\draw[{col(it['color'])},line width={it['lw']:.2f}pt{',dashed' if it['ls'] == '--' else ''}] "
                        + " -- ".join(pt(p) for p in it["pts"]) + ";")
        elif t == "arrow":
            (px, py), (qx, qy) = it["p"], it["q"]
            mx, my = (px + qx) / 2, (py + qy) / 2
            dx, dy = qx - px, qy - py
            cx, cy = mx + it["rad"] * dy, my - it["rad"] * dx      # arc3 control point (approx.)
            head = "-{Stealth[length=3.2pt,width=2.6pt]}" if it["head"] else "-"
            dash = ",dashed" if it["ls"] == "--" else ""
            if abs(it["rad"]) > 1e-6:
                c1 = (px + 2 / 3 * (cx - px), py + 2 / 3 * (cy - py))
                c2 = (qx + 2 / 3 * (cx - qx), qy + 2 / 3 * (cy - qy))
                body.append(rf"\draw[{head},{col(it['color'])},line width={it['lw']:.2f}pt{dash}] "
                            f"{pt(it['p'])} .. controls {pt(c1)} and {pt(c2)} .. {pt(it['q'])};")
            else:
                body.append(rf"\draw[{head},{col(it['color'])},line width={it['lw']:.2f}pt{dash}] "
                            f"{pt(it['p'])} -- {pt(it['q'])};")
        elif t == "circle":
            opts = [f"fill={col(it['fc'])}"] + ([f"draw={col(it['ec'])}", f"line width={it['lw']:.2f}pt"] if it["ec"] else [])
            body.append(rf"\path[{','.join(opts)}] {pt(it['c'])} circle ({it['r'] * s:.3f});")
        elif t == "text":
            anchor = {("center", "center"): "center", ("center", "top"): "north", ("center", "bottom"): "south",
                      ("left", "center"): "west", ("right", "center"): "east", ("left", "top"): "north west",
                      ("left", "bottom"): "south west", ("right", "top"): "north east",
                      ("right", "bottom"): "south east"}.get((it["ha"], it["va"]), "center")
            font = rf"\fontsize{{{it['size']:.1f}}}{{{it['size'] * 1.15:.1f}}}\selectfont"
            if it["bold"]:
                font += r"\bfseries"
            if it["italic"]:
                font += r"\itshape"
            halo = ",fill=white,fill opacity=0.8,text opacity=1" if it["halo"] else ""
            # font= (not inline) so every line of a multi-line label gets the same size
            body.append(rf"\node[anchor={anchor},inner sep=0.5pt,align=center,font={{{font}}},text={col(it['color'])}{halo}] "
                        rf"at {pt((it['x'], it['y']))} {{{_tex(it['s'])}}};")
        elif t == "plane_text":
            # decal text: emit the exact outline used by matplotlib (identical orientation, no LaTeX font)
            from matplotlib.textpath import TextPath
            from matplotlib.transforms import Affine2D
            tp = TextPath((0, 0), it["s"], size=1.0)
            bb = tp.get_extents()
            k = it["size"] / 72.0 / (width_in / (x1 - x0))          # data units per pt of text
            (ax_, ay_), (bx_, by_) = it["a"], it["b"]
            tr = Affine2D().translate(-bb.x0 - bb.width / 2, -bb.y0 - bb.height / 2) + \
                Affine2D.from_values(ax_ * k, ay_ * k, bx_ * k, by_ * k, it["x"], it["y"])
            polys = tr.transform_path(tp).to_polygons()
            if polys:
                d = " ".join(" -- ".join(pt(p) for p in poly) + " -- cycle" for poly in polys if len(poly) > 2)
                body.append(rf"\fill[{col(it['color'])},even odd rule] {d};")
    family_cmd = r"\renewcommand{\familydefault}{\sfdefault}" if family == "sans" else ""
    head = [r"\documentclass[tikz,border=1pt]{standalone}", r"\usepackage[T1]{fontenc}",
            (r"\IfFileExists{mathptmx.sty}{\usepackage{mathptmx}}{\IfFileExists{lmodern.sty}{\usepackage{lmodern}}{}}"
             if family == "serif" else r"\IfFileExists{helvet.sty}{\usepackage{helvet}}{}"), family_cmd,
            r"\usepackage{graphicx}\usetikzlibrary{arrows.meta}", r"\begin{document}", r"\begin{tikzpicture}"]
    defs = [rf"\definecolor{{{v}}}{{HTML}}{{{k}}}" for k, v in colors.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(head[:4] + head[4:5] + defs + head[5:] + body + [r"\end{tikzpicture}", r"\end{document}", ""]))
    return path
