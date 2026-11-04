# Aesthetic rubric

`check_figure.py` prints an **AESTHETIC SCORE 0–100** after the hard checks. It is soft: it never fails a
figure. Use it to rank drafts and to choose what to fix first. Hard errors (overlaps, clipping, width, fonts)
remain FAIL in the checks above it.

| Score | Meaning | Action |
|---|---|---|
| ≥ 85 | Paper-ready | Look at the PNG once more, then ship |
| 70–84 | Polish | Fix the top 1–2 penalties, re-render |
| < 70 | Rework | Change the layout (rows/columns, venue, height), not just offsets |

The score is 100 minus the penalties below, minus 2 per WARN from the hard checks.

## The 10 automatic criteria

| # | Criterion | How it is measured | Max penalty | Typical fix |
|---|---|---|---|---|
| 1 | `arrow_crossings` | Proper crossings between arrow shafts (heads stripped). A crossing within 6 pt of an arrow end does not count, because shared ports are fine | 15 | `connector: "elbow"` with `elbow: "vh"/"hvh"`, `route: "over"`, or reorder nodes |
| 2 | `alignment` | Same-size blocks (±15 %) whose centres are 0.4–3 pt apart on both axes. Anything that far off looks unintentional | 10 | Snap `pos` to round numbers, or use `layouts` (row/column/grid/pyramid) |
| 3 | `ink_balance` | Ratio of the densest to the sparsest PNG quadrant. Penalised above 3× | 10 | Move a panel, zoom or legend to the sparse side, or shorten the canvas there |
| 4 | `empty_space` | Largest blank rectangle inside the ink bounding box (grid of ~24 cells). Penalised above 12 % | 12 | Fill the hole (zoom-in, legend, callout) or tighten positions |
| 5 | `margins` | Widest blank page margin. Penalised above 6 %, which usually means an invisible element extends the canvas | 6 | Remove the stray element, or move notes and the title closer |
| 6 | `aspect_ratio` | H/W: 0.18–0.75 for double-column, 0.35–1.3 for single-column | 8 | Too tall → lay stages out horizontally. Too flat → stack them in two rows or use `cvpr-col` |
| 7 | `label_distance` | Labels with no ink within 10 pt around them, so their owner is ambiguous | 8 | `label_pos`, `label_offset`, or a callout with a leader line |
| 8 | `text_contrast` | WCAG ratio between the 3rd and 97th luminance percentiles under each text box. Must be ≥ 3:1 | 12 | Dark text on light faces. Arrow-coloured labels are darkened automatically by `style.legible` |
| 9 | `font_sizes` | Number of distinct sizes. At most 3 (title / body / small) | 6 | Remove `font_size` overrides |
| 10 | `density` | Ink coverage. Below 15 % reads as a sparse box-and-arrow figure; above 75 % reads as clutter | 10 | Sparse → textures, `slices`, overlays, panels, zoom. Cluttered → fewer labels, wider venue |

## Visual review (do this yourself after the score)

Open the PNG and a 2× crop of the densest area, then answer these:

1. **One reading direction.** Does data flow left→right (or bottom→top), with no arrows doubling back?
2. **Hierarchy.** Are the main stages visually heavier (3D, colour) than helpers (flat boxes, grey)?
3. **Grouping.** Do panels and brackets match how the method is described in the text?
4. **Semantic colour.** Does each colour mean one thing (kind), with at most about 6 colours?
5. **Concreteness.** Does at least one real-looking image, feature map or overlay show *what* the data is?
6. **Detail where the novelty is.** Is the novel module zoomed in or more detailed than the standard parts?
7. **Consistent depth.** Do all 3D blocks use the same projection angle, with no block flattened by accident?
8. **Quiet lines.** Are arrows thinner than outlines of emphasis, with no arrow running along a block edge?
9. **Captions vs labels.** Are long explanations in the caption, with only short labels (≤ 3 words) in the figure?
10. **Greyscale.** Is the figure still readable printed in black and white (`"palette": "print"` in the spec, or the `greyscale` check)?

Give each item 0, 1 or 2 points. A figure is ready when the automatic score is ≥ 85 and the visual score is ≥ 16/20.
