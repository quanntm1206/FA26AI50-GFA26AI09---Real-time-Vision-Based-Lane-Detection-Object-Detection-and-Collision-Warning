---
name: drawing-3d-paper-figures
description: "Draws publication-quality pseudo-3D paper figures purely in code: tensor-block CNN architecture diagrams (ResNet, FPN, YOLO, CLRNet, U-Net style) and isometric system pipelines with device icons, exported as vector PDF/SVG plus 300 dpi PNG at exact CVPR/IEEE/NeurIPS column widths. Use whenever the user asks for an architecture diagram, model figure, network figure, pipeline or system overview, teaser figure, isometric diagram, PlotNeuralNet-style figure, or says vẽ sơ đồ kiến trúc, vẽ pipeline, hình 3D cho paper/báo cáo, even if they do not mention 3D or matplotlib. No AI image generation, no LaTeX required."
license: MIT, see LICENSE.txt
compatibility: Python 3.9+ with matplotlib and numpy (Pillow for PNG checks). Optional pdflatex for the TikZ fallback. Works offline.
---

# Drawing 3D-style paper figures in code

Two figure families, one engine. Every figure is described by a small **JSON spec**; you edit the spec,
never the drawing code. Scripts render it with matplotlib to exact print width and check it.

| Figure | Script | Projection | Example spec |
|---|---|---|---|
| Network architecture (3D tensor blocks) | `scripts/render_arch.py` | oblique cabinet, 35 deg, depth x0.5 | `assets/examples/resnet18_fpn_clrnet.json`, `resnet18_fpn_yolo.json` (full width), `resnet18_fpn_yolo_column.json` (one column), `yolop_multitask.json` (multi-head, IEEE) |
| System / deployment pipeline (isometric) | `scripts/render_pipeline.py` | 30 deg isometric | `assets/examples/adas_phone_pipeline.json` |

Never draw these with an image generator, `mplot3d` (its z-sorting breaks adjacent faces) or Graphviz/Mermaid
(2D only). Never set `text.usetex`.

## Workflow (follow in order)

1. **Check the environment** - `python scripts/check_env.py`. Needs only matplotlib + numpy. If `pdflatex`
   is present the TikZ fallback can compile too. Run all commands from this skill's folder (or prefix the
   script paths with the skill directory, e.g. `${CLAUDE_SKILL_DIR}/scripts/...` in Claude Code).
2. **Write the spec** - copy the closest file from `assets/examples/` into the working/output folder and edit it
   to the user's model or system. Use real tensor shapes (C, H, W) and real module names. Read
   `references/spec_schema.md` for every field. Pick the venue width now (`cvpr-col`, `cvpr-full`,
   `ieee-col`, `ieee-full`, `neurips`, `word`, ...); never rescale the figure later.
3. **Render**
   ```
   python scripts/render_arch.py     --spec my_arch.json --out out/arch
   python scripts/render_pipeline.py --spec my_pipe.json --out out/pipe
   ```
   Outputs: `out/X.pdf` (vector, TrueType fonts), `out/X.svg`, `out/X.png` (300 dpi), `out/X.layout.json`.
4. **Automatic check** - `python scripts/check_figure.py out/arch`. It FAILs on wrong width, Type 3 fonts,
   text < 5 pt, label/label or label/block collisions, arrows crossing labels, clipped text, bad PNG dpi;
   it WARNs on colour-blind confusion, > 6 colours, low face contrast. Fix every FAIL by editing the spec:
   `label_pos` / `label_side`, `label_offset`, `gap`, `row_gap`, `dx`, group `label_pos`, `route: "over"`.
5. **Look at it** - open the PNG with the image viewer/Read tool. Check what the checker cannot: does the flow
   read left-to-right, do arrows land on the right block, is the 3D depth convincing, is anything cramped,
   is it still readable in greyscale. Also crop the densest region with Pillow
   (`Image.open(png).crop(box).save(...)`) and view it at full resolution. Keep full-width figures at
   height <= 0.5 x width.
6. **Iterate** at most 3 times (steps 2-5), then deliver: PDF (for LaTeX), PNG (for Word/slides), SVG
   (editable) **and the spec JSON**, so later edits are data-only. State the venue width used.

Optional fallback when the user's paper is LaTeX and fonts must match the body text exactly:
`python scripts/to_tikz.py --spec my_arch.json --out out/arch --family serif` writes `arch.tex` (same geometry)
and compiles it if `pdflatex` exists. See `references/tikz_fallback.md`.

## Design rules (short version - full list in `references/design_rules.md`)

- One projection and one light direction per figure (light from top-left: top face lighter, side darker).
  Do not mix oblique blocks and isometric scenes in one figure; make two panels instead.
- Colour encodes **module type**, 3-5 kinds + neutral grey; colours come from `figkit/style.py`
  (Paul Tol light, colour-blind safe; `"palette": "print"` if the paper may be printed in greyscale). Reserve the accent (vermillion `accent`) for "ours"/warnings only.
  Colour is never the only cue: every block also has a text label.
- Block size encodes tensor size: thickness ~ log2(C), height/depth ~ sqrt(H), sqrt(W). Label `C x H x W`.
- Text 6-8 pt at final print size, same family as the paper (`family: "serif"` for Times-like papers,
  `"sans"` otherwise). Short labels; put long explanations in the caption.
- One arrow style for data flow; dashed = optional/training-only; lateral/skip paths in the dark-blue
  `lateral` colour. No gradients, glows, bevels or blurred drop shadows.
- Leave whitespace: if the checker reports collisions, increase `gap`/`row_gap` before shrinking fonts
  (`render_arch.py` already retries with wider gaps twice).
- Text keeps its pt size while geometry shrinks with the width, so a one-column figure (3.25-3.5 in) must carry
  less: about 8 blocks, channel-only sublabels (`"sublabel": "256"`), `"font_size": 6`, no legend, no op labels.
  Start from `resnet18_fpn_yolo_column.json`. More than ~10 blocks belongs in a full-width `figure*`.

## Extending

- New block kinds/colours: add to `KIND_COLORS` in `scripts/figkit/style.py`.
- New device icons: add a function to `scripts/figkit/icons.py` (compose `box`, `face_poly`, `circle_pts`)
  and register it in `ICONS`. Return `cx, cy, r, top` (+ `front`) so arrows and labels attach correctly.
- Custom figures: import `figkit` (`Canvas`, `blocks3d.cuboid`, `iso.box`, `export.render`) in a short script;
  geometry is in data units, `export.render` handles sizing, export and the layout file for the checker.
  Read `references/isometric_math.md` before writing new isometric geometry.

## Reference files

- `references/spec_schema.md` - every spec field for both figure types, with examples.
- `references/design_rules.md` - colour, shading, projection, typography and layout rules with sources.
- `references/isometric_math.md` - projection formulas, painter's order, decals, common bugs.
- `references/export_venues.md` - venue widths, inserting PDF/SVG/PNG into LaTeX and Word.
- `references/tikz_fallback.md` - TikZ/PlotNeuralNet notes and pitfalls.
