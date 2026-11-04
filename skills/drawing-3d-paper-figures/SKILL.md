---
name: drawing-3d-paper-figures
description: "Draws publication-quality pseudo-3D paper figures purely in code: tensor-block CNN architecture diagrams (ResNet, FPN, YOLO, CLRNet, U-Net, BEVFormer/transformer style), isometric system pipelines with device icons and isometric ADAS teaser scenes (road, ego car, 3D boxes, distance/TTC, FCW/LDW zones), exported as vector PDF/SVG plus 300 dpi PNG at exact CVPR/IEEE/NeurIPS column widths. Use whenever the user asks for an architecture diagram, model figure, network figure, pipeline or system overview, teaser figure, isometric diagram, PlotNeuralNet-style figure, or says vẽ sơ đồ kiến trúc, vẽ pipeline, hình 3D cho paper/báo cáo, even if they do not mention 3D or matplotlib. No AI image generation, no LaTeX required."
license: MIT, see LICENSE.txt
compatibility: Python 3.9+ with matplotlib and numpy (Pillow for PNG checks). Optional pdflatex for the TikZ fallback. Works offline.
---

# Drawing 3D-style paper figures in code

Two figure families, one engine. Every figure is described by a small **JSON spec**; you edit the spec,
never the drawing code. Scripts render it with matplotlib to exact print width and check it.

| Figure | Script | Projection | Example spec |
|---|---|---|---|
| Network architecture (3D tensor blocks) | `scripts/render_arch.py` | oblique cabinet, 35 deg, depth x0.5 | `assets/examples/resnet18_fpn_clrnet.json`, `resnet18_fpn_yolo.json` (full width), `resnet18_fpn_yolo_column.json` (one column), `yolop_multitask.json` (multi-head, IEEE) |
| **Detailed paper figure** (slabs with images/feature maps, panels, zoom-in, losses) | `scripts/render_arch.py` | oblique slabs + blocks | `assets/examples/clrnet_detailed.json`, `yolop_detailed.json`, `ufldv2_student_detailed.json` |
| **BEV / transformer figure** (camera ring, trapezoid encoder, × N blocks, tokens, anchors, attention matrix) | `scripts/render_arch.py` | oblique | `assets/examples/bevformer_style.json` |
| System / deployment pipeline (isometric) | `scripts/render_pipeline.py` | 30 deg isometric | `assets/examples/adas_phone_pipeline_detailed.json` (screens show images, GPU cards, FPS gauge, frame cards), `adas_phone_pipeline.json` (plain) |
| **Teaser scene / Figure 1** (road, ego car, 3D boxes, d / TTC, FCW / LDW zones, camera frustum) | `scripts/render_scene.py` | 30 deg isometric | `assets/examples/adas_teaser_fcw_ldw.json` |

Starting points without coordinates: `assets/templates/transformer_bev_encoder.json` (BEVFormer-like encoder,
auto-sized boxes in a `column` layout), `assets/templates/unet_encoder_decoder.json` and
`assets/templates/lane_row_anchor_column.json` (one IEEE column, lane detector, chained layouts, zero `pos`).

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
   python scripts/render_scene.py    --spec my_scene.json --out out/teaser
   ```
   Outputs: `out/X.pdf` (vector, TrueType fonts), `out/X.svg`, `out/X.png` (300 dpi), `out/X.layout.json`.
   For hand-placed detailed figures add `--grid` to also get `out/X_grid.png` with data coordinates.
4. **Automatic check** - `python scripts/check_figure.py out/arch`. It FAILs on wrong width, Type 3 fonts,
   text < 5 pt, label/label or label/block collisions, arrows crossing labels, clipped text, bad PNG dpi;
   it WARNs on arrows running through unrelated blocks, blocks sitting on each other, colour-blind confusion, > 6 colours, low face contrast, greyscale collisions and embedded raster
   images (expected when textures are used). Fix every FAIL by editing the spec:
   `label_pos` / `label_side`, `label_offset`, `gap`, `row_gap`, `dx`, group `label_pos`, `route: "over"`.
   It then prints a soft **AESTHETIC SCORE 0-100** with the top penalties and a fix for each (arrow crossings,
   near-miss alignment, ink balance, empty regions, margins, aspect ratio, floating labels, text contrast, font
   sizes, density). Aim for >= 85; below 70 change the layout, not just offsets. Rubric and the 10-point visual
   review: `references/aesthetic_rubric.md`.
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

## Make it detailed - what strong CV papers do (CLRNet, YOLOP, HybridNets, BEVFormer, LaneATT, SAM)

Default to the **detailed** style for any paper/report figure; the plain block style is for quick sketches.

1. **Show real data at both ends**: the input frame on a tilted slab (`"shape": "slab"`,
   `"texture": {"type": "image", "path": "frame.jpg"}`) and the prediction drawn on the output
   (`"overlays": ["lanes"]`, `"drivable"`, `"boxes"`). Prefer a real frame from the user's dataset; the built-in
   `"road"` texture is a code-drawn placeholder (say so in the caption if it is used).
2. **Feature maps as stacked slabs** (pyramids bottom-to-top) with `"heatmap"` textures; one colormap per stage
   family (e.g. viridis backbone, magma refined levels). Detection maps as slabs with `"boxes"`.
3. **Group into titled panels** (`panels` with `title`, dotted/dashed frame) following the data flow:
   Backbone | Neck | Heads; or (a)(b)(c) sub-figures with a caption band (`"caption": "(a) ..."`).
4. **Zoom into the key module** with an inset panel and dashed connector lines (`zooms`), as CLRNet's ROIGather
   or BEVFormer's attention insets. Inside: small cuboids, `op` nodes (⊗ ⊕), step labels on arrows (Resize, FC).
5. **Math notation** for tensors and outputs (`"$L_0$"`, `"$P_i$"`, `"$\\mathbf{F}$"`), losses as boxes
   (dashed red border for the proposed loss), priors/refinement as red dashed curved arrows (`arrows`).
6. **Orthogonal (elbow) connectors** for long multi-branch links (`"connector": "elbow"`), straight arrows inside a
   stage. Keep one arrow colour per path type.
7. **Use the specialised primitives** instead of plain boxes when the method has them (full table in
   `references/visual_patterns.md`): `slices` for multi-channel tensors, `features` textures computed from the
   input image (C3/C4/C5 visibly match the frame), lane overlays (`row_anchors`, `anchor_lines`, `lane_priors`,
   `lane_points`, `boxes3d`), `trapezoid`, `tokens` grids, `anchor` cubes, `camera_ring`, `timeline`, `matrix`,
   `op` `topk`, `frustums`, `bev_scene`/`lidar` textures, panel `repeat: "× 6"`, `brackets` for sections.
8. **Let the renderer lay out**: `layouts` (row / column / grid / pyramid), `"size": "auto"` boxes and
   `"label_pos": "auto"` remove most hand-placed coordinates.
9. Isometric systems: put **images on device screens** (`"screen": {"type": "road", "overlays": [...]}`) so the
   reader sees what each device shows; avoid icons hiding arrows (`check_figure.py` FAILs on occlusion).

## Design rules (short version - full list in `references/design_rules.md`)

- One projection and one light direction per figure (light from top-left: top face lighter, side darker).
  Do not mix oblique blocks and isometric scenes in one figure; make two panels instead.
- Pick one `theme` per paper (`cvpr-pastel` default, `warm`, `blueprint`, `print`) and keep it for every figure.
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
- `references/visual_patterns.md` - patterns from CLRNet, YOLOP, BEVFormer, PETR, Sparse4D, UniAD ... -> which feature draws each.
- `references/aesthetic_rubric.md` - what the aesthetic score measures, thresholds, and the visual review checklist.
