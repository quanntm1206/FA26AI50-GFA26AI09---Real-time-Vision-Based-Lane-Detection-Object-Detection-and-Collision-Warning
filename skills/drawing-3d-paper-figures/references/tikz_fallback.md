# TikZ fallback

`python scripts/to_tikz.py --spec X.json --out out/X [--family serif]`

- Writes `out/X.tex` (standalone TikZ, same geometry as the matplotlib render) and compiles it with
  `pdflatex` when available (MiKTeX on Windows auto-installs `standalone`; TeX Live needs
  `texlive-latex-extra`). The compiled PDF replaces the matplotlib PDF of the same stem; the PNG/SVG remain
  from matplotlib.
- Text is typeset by LaTeX (`helvet` for sans, Latin Modern for serif) so it matches the paper body.
  Unicode × → ≥ ≤ ⊕ ° are converted to math; `& % # _ { }` are escaped.
- Floor decals are emitted as filled outlines (identical to matplotlib), not LaTeX text.
- Use it only when fonts must match exactly; the matplotlib PDF is the default deliverable.

## PlotNeuralNet (reference, not used by default)
HarisIqbal88/PlotNeuralNet (MIT, ~25k stars) has been unmaintained since Nov 2020. Its `tikzmake.sh` deletes every
`*.tex` file in the folder after compiling - never run it next to your own .tex files; run
`python arch.py && pdflatex arch.tex` instead. Its 3D look comes from 40 % opacity faces plus dashed hidden edges
(no per-face shading); there is no FPN example, so multi-branch layouts must be positioned by hand. This skill
reproduces the look with explicit per-face shading and automatic layout, without TeX.
