# Design rules for pseudo-3D paper figures

Rules with a source are marked [src]; the rest are engineering defaults used by this skill.

## Colour
- Colour must not be the only distinguishing feature; add a second cue (label, shape, line style). [src: CVPR author kit]
- About 8 % of men of Northern European descent have red-green colour blindness; use colour-blind-safe
  palettes and avoid red/green pairs. [src: Wong 2011, Nature Methods]
- Palettes: Paul Tol "light" for fills (`#77AADD #99DDFF #44BB99 #BBCC33 #AAAA00 #EEDD88 #EE8866 #FFAABB #DDDDDD`),
  Tol "dark"/high-contrast for lines and text (`#004488 #DDAA33 #BB5566`), Okabe-Ito
  (`#E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7 #999999`) for saturated accents. [src: tol-colors, R grDevices]
- 3-5 colours for module *types* plus neutral grey; one saturated accent reserved for the proposed module or warnings.
- `check_figure.py` simulates deuteranopia/protanopia (Machado 2009 matrices) and warns when two module colours
  fall below dE 10.

## Light and shading
- One light direction for the whole figure (and the whole paper), from the top-left: top face lightest,
  face toward the light mid, far face darkest. [src: IBM isometric style; pixel-art shading guides]
- Ratios used here (no source gives numbers): oblique blocks top x1.35 toward white, front 1.0, side x0.75;
  isometric boxes top 100 %, +x face 86 %, +y face 72 %. Outline = fill x0.45, 0.5 pt.
- Flat fills only: no gradients, glow, bevel, blur or heavy drop shadow ("chartjunk"). [src: Rougier et al. 2014]
- Isometric drop shadow: footprint offset (+0.3, +0.3) at 12 % black, drawn under the platform.

## Projection
- Tensor blocks: oblique/cabinet (front face stays a true rectangle = C x H, depth = W at 35 deg, x0.5).
- Systems: 30 deg isometric. Never perspective for quantitative blocks (equal tensors would look different).
- One projection per figure.

## Encoding sizes
- Thickness ~ log2(C) (3...512 channels -> about 1:5.5 instead of 1:170); height/depth ~ sqrt(spatial size).
- Always print `C×H×W` (or the shape that matters) next to the block; the drawing is only indicative.

## Typography
- Design at final width: CVPR/ICCV column 3.25 in, text width 6.875 in; ICLR/NeurIPS 5.5 in. [src: CVPR kit, ICLR template]
- Figure text 6-9 pt (never below 5-6 pt); CVPR callouts at most 9 pt; body text 10 pt Times. [src: CVPR kit]
- Match the paper family: serif papers -> `family: "serif"`; sans for slides and most ML papers.
- Sentence case, short labels, units in labels, math with mathtext (`$\times$` is fine as the × character).
- Fonts must be embedded as TrueType/Type 42, never Type 3 (`pdf.fonttype = 42`). [src: matplotlib rc; IEEE PDF eXpress]

## Arrows and layout
- One arrow style for data flow; dashed for optional/training-only; distinct colour for lateral/skip paths. Many
  well-cited diagrams use a single arrow type. [src: Marshall et al., PLOS ONE 2025]
- Left-to-right (or top-to-bottom) reading order; parallel branches stacked; merge points shown with an op node.
- Arrows attach to face centres and never cross labels (`check_figure.py` enforces this).
- Group modules with a dashed frame and an italic group label; do not nest more than two levels.

## Export
- Vector PDF for LaTeX, SVG for editing (text kept as text), PNG 300 dpi (photos) / 600 dpi (line art for IEEE).
- PDF should be < 1 MB and contain no raster images for a pure diagram.

## Common mistakes the checklist catches
1. Figure designed large then scaled down -> 4 pt text. 2. Type 3 fonts. 3. Labels on top of dark faces.
4. Arrows through text. 5. Too many colours / rainbow. 6. Mixed projections. 7. Gradients and shadows.
8. Inconsistent block scaling. 9. Missing tensor shapes. 10. Legend that repeats the labels. 11. Clipped
curves at the border. 12. Raster screenshot pasted into a vector PDF.
