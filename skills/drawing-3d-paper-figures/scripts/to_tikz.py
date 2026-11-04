#!/usr/bin/env python3
"""Fallback: write a standalone TikZ .tex for any spec (arch or pipeline) and compile it if pdflatex exists.

Usage: python scripts/to_tikz.py --spec X.json --out out/fig [--venue cvpr-full] [--family serif]
The geometry is identical to the matplotlib render; LaTeX typesets the text so fonts match the paper.
Never use PlotNeuralNet's tikzmake.sh in the same folder: it deletes every *.tex file.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import export, style, tikz  # noqa: E402
import render_arch  # noqa: E402
import render_pipeline  # noqa: E402
import render_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--venue", default=None)
    ap.add_argument("--family", default=None, choices=["sans", "serif"])
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    venue = a.venue or spec.get("venue", "cvpr-full")
    family = a.family or spec.get("family") or style.default_family(venue)
    width = spec.get("width_in") or style.VENUE_WIDTHS[venue]
    kind = spec.get("type") or ("pipeline" if "platforms" in spec else "arch")
    builders = {"pipeline": lambda: render_pipeline.build(spec), "scene": lambda: render_scene.build(spec, width)}
    cv = builders.get(kind, lambda: render_arch.build(spec, width))()
    lay = export.render(cv, a.out, venue=venue, family=family, width_in=width)  # also gives the matplotlib version
    tex = tikz.emit(cv, a.out + ".tex", lay["width_in"], lay["extent"], family)
    print("saved", tex)
    exe = shutil.which("pdflatex")
    if not exe:
        print("pdflatex not found: compile later with  pdflatex", os.path.basename(tex))
        return
    d = os.path.dirname(os.path.abspath(tex))
    r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", os.path.basename(tex)], cwd=d,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        sys.exit("pdflatex failed; the matplotlib PDF is still valid")
    print("compiled", tex[:-4] + ".pdf (overwrites the matplotlib PDF of the same stem)")


if __name__ == "__main__":
    main()
