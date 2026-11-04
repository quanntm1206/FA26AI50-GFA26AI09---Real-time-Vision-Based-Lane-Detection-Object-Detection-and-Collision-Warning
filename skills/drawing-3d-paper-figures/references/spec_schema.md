# Spec format

Both scripts read one JSON file. Unknown keys are ignored. Coordinates are abstract "data units";
the renderer scales everything to the venue width, so only proportions matter.

## Common keys

| Key | Default | Meaning |
|---|---|---|
| `type` | - | `"arch"`, `"pipeline"` or `"scene"` (used by `to_tikz.py`) |
| `venue` | `"cvpr-full"` | print width: `cvpr-col` 3.25 in, `cvpr-full` 6.875, `ieee-col` 3.5, `ieee-full` 7.16, `neurips`/`iclr` 5.5, `icml-col` 3.25, `icml-full` 6.75, `word` 6.27, `slide` 10 |
| `width_in` | - | explicit width in inches (overrides `venue`) |
| `family` | serif for `ieee-*`, else sans | `"sans"` (Helvetica/Arial/Liberation Sans) or `"serif"` (Times/Liberation Serif) |
| `palette` | `"light"` | `"light"` pastel (colour-blind safe) or `"print"` (also distinct in greyscale) |
| `theme` | `"cvpr-pastel"` | whole look (kind colours, edge colours, panel frame/fill/band): `cvpr-pastel`, `warm` (CLRNet-like orange/cream), `blueprint` (blues/greys, good with `family: serif` for transformer papers), `print` |

## Architecture spec (`render_arch.py`)

```json
{
 "type": "arch", "venue": "cvpr-full", "gap": 0.75, "row_gap": 2.0,
 "scale": {"channel": 0.18, "spatial": 0.225},
 "nodes": [
  {"id": "C3", "C": 128, "H": 40, "W": 100, "kind": "backbone"},
  {"id": "P3", "row": 1, "align": "C3", "C": 64, "H": 40, "W": 100, "kind": "neck"},
  {"id": "head", "row": 1, "label": "CLRNet head", "sublabel": "ROIGather x3", "size": [0.45, 1.6, 2.2],
   "kind": "head", "dx": 0.6, "label_pos": "below"}
 ],
 "edges": [
  {"from": "C3", "to": "P3", "style": "lateral", "label": "1x1"},
  {"from": "P5", "to": "P4", "style": "lateral", "op": "+", "label": "up x2"},
  {"from": "P3", "to": "head", "route": "over", "rad": -0.3}
 ],
 "groups": [{"members": ["P3", "P4", "P5"], "label": "FPN neck", "label_pos": "above"}],
 "legend": {"backbone": "ResNet-18 stage", "neck": "FPN level", "head": "Lane head"}
}
```

### nodes (drawn in list order; a node can only `align` to an earlier node)
| Key | Meaning |
|---|---|
| `id` | unique name, also the default label |
| `C`, `H`, `W` | tensor shape; block thickness = `channel`*log2(C), height = `spatial`*sqrt(H), depth = `spatial`*sqrt(W) |
| `size` | `[thickness, height, depth]` in data units, overrides C/H/W sizing (heads, outputs, ops) |
| `kind` | colour key: `input stem backbone neck head fusion output ours lane object depth neutral` or a hex colour |
| `row` | 0 = main row; 1, 2, ... rows above; -1, -2 ... rows below (e.g. detection on top, segmentation below). Rows are stacked from the tallest block of each row + `row_gap` |
| `align` | id of an earlier node: same left x (stack a neck level above its backbone stage) |
| `x`, `dx`, `dy` | absolute x, or extra shift in data units after placement (`dy` > 0 moves the block up; other rows are not recomputed) |
| `label`, `sublabel` | first line / second line; sublabel defaults to `C×H×W`; `"dims": false` hides it |
| `label_pos` | `"below"` (default in row 0) or `"above"` (default in other rows) |
| `dashed` | dashed outline (optional / training-only module) |

### Shapes and textures (detailed figures)
| `shape` | size | notes |
|---|---|---|
| `cuboid` (default) | `[thickness, height, depth]` or C/H/W | `"texture"` on the larger visible face by default; force with `"texture_face": "front"` (C x H) or `"side"` (W x H); `"grid": [nx, ny, nz]` draws voxel cells (BEV grids) |
| `slab` | `[width, depth, thickness]` or from H/W | flat plate lying on the ground (YOLOP / HybridNets / CLRNet feature map); texture on the top face |
| `box` | `[w, h]` | rounded module box with the label inside (use `\n` for two lines; `check_figure.py` FAILs if the text overflows the box); `"edge_color"`, `"dashed"` (loss boxes), `"depth"` (offset darker copy = extruded look; leave 0 for flat boxes), `"bold"` |
| `image` | `[w, h]` | flat thumbnail with border (SAM / LaneATT style input or output) |
| `tokens` | `[s]` + `"n"` | column of n squares (embeddings / queries) |
| `op` | `"r"` | stand-alone operator circle, `"symbol"`: ⊗ ⊕ × σ ... (drawn with mathtext); `"symbol": "topk"` = hourglass top-k filter |
| `trapezoid` | `[w, h]` | encoder/decoder funnel; `"narrow": "right"/"left"`, `"taper"` (0-1), `"dashed"` |
| `tokens` + `grid` | `[s]` | `"grid": [rows, cols]` grid of query/memory tokens, `"colors": [...]` one per row, `"outline_only"`, `"dots"` (··· column) |
| `anchor` | `[s]` | wire-frame 3D anchor cube with dashed hidden edges (Sparse4D / StreamPETR) |
| `camera_ring` | `[w, h]` | 6 camera thumbnails around a top-view ego car (`"n"`, `"seed"`) |
| `timeline` | `[s]` | `"n"` frame boxes, `"current"` index (drawn as the ego car), history blue / future grey |
| `matrix` | `[w, h]` | attention / correlation heatmap (`texture` defaults to `{"type": "attention", "n": 12}`) |

**Size order differs by shape**: cuboid `[thickness, height, depth]` (thickness = channels, drawn left-right),
slab `[width, depth, thickness]` (a plate lying on the ground; `pos` is the lower-left of its front edge and the
top face recedes up-right by about 0.75 x depth), box/image/matrix `[w, h]`. Use `--grid` to see footprints.

Any cuboid or slab also takes `"slices": n` (n offset sheets behind it = multi-channel tensor, `"slice_step"`).
Boxes take `"size": "auto"`: sized to the measured label (two-pass render).
`"label_pos": "auto"` tries below/above/right/left and keeps the position with the fewest collisions.

`texture` (all procedural, seeded, drawn with numpy - no AI):
| type | keys | look |
|---|---|---|
| `road` | `seed`, `night`, `rain`, `bend` (-0.4..0.4 curve), `traffic`: `cars` / `vn` (many motorbikes) / `none` | perspective road with kerbs, trees, poles, sky gradient, vehicles with tail lights and shadows |
| `features` | `of` (source texture, default the same road), `stride` 4-32, `mode`: `edges` / `activation`, `cmap` | feature map computed from the input image (Sobel + pooling), so C3/C4/C5 visibly match the input |
| `heatmap` | `seed`, `cmap` | random smooth blobs |
| `boxes` | `n`, `color` | detection map |
| `bev` / `bev_scene` | `cells`; `objects`, `lanes` | BEV grid / top-view scene with ego car, cars and lane lines |
| `lidar` | `seed`, `color`, `density` (1.0), `size` (point radius px, 2), `objects`, `object_color` | point cloud seen from above (raise `size` / `density` on small slabs) |
| `attention` | `n`, `cmap` | attention matrix |
| `image` | `path` | a real frame (preferred for input/output) |
| `flat` | `color` | plain colour |

`"overlays"` (on road / image textures; string or `{"kind", "color"}`): `lanes` (ego boundaries), `all_lanes`,
`drivable`, `boxes`, `boxes3d` (projected 3D boxes), `lane_points`, `row_anchors` (UFLD), `anchor_lines` (LaneATT),
`lane_priors` (CLRNet). Overlays share the road geometry of the same `seed`/`bend`, so they land on the drawn lanes.
`label_pos` also accepts `"left"`, `"right"`, `"on"` (on the top face / inside a box) and `"none"`.
`"pos": [x, y]` places a node absolutely (lower-left of its front face) and ignores rows - use it for hand-laid
detailed figures; rows and `align` still work for the rest.

### edges
| Key | Meaning |
|---|---|
| `from`, `to` | node ids; anchors are chosen automatically (right->left in a row, top->bottom between rows) |
| `style` | `main` (grey), `lateral` (dark blue), `skip`/`optional` (dashed grey), `highlight`, `accent` |
| `color` | explicit colour (overrides style colour) |
| `op` | op node in the middle of the edge; any short text: `"+"`, `"×"`, `"C"` (concat), `"σ"` |
| `label` | small text next to the arrow / under the op |
| `route` | `"over"`: leave from above the source label and curve into the target's top (long skips); `"under"` |
| `rad` | curvature (arc3), negative = bend upwards for left-to-right edges |
| `from_anchor`, `to_anchor` | override the automatic anchors: `left right out top bottom above center` (`out` = outer edge of the side face). Use when several edges leave one node and should not share a start point |

| `connector` | `"elbow"` with `"elbow": "hvh" / "vhv" / "hv" / "vh"` and `"frac"` (where the middle segment sits) |
| `from_offset`, `to_offset` | `[dx, dy]` nudges of the end points |
| `label_offset` | `[dx, dy]` shift of the edge label (useful where elbow branches fork) |

### free arrows / texts / panels / zooms (detailed figures)
- `arrows`: `[{"pts": [[x, y], [x, y], ...], "color": "#D62728", "ls": "--", "rad": -0.3}]` - 2 points = (curved) arrow,
  more points = poly-line.
- `texts`: `[{"x", "y", "text": "refined $P_0$", "size", "color", "ha", "va", "halo"}]`.
- `panels`: `[{"id", "members": [...] or "rect": [x0, y0, x1, y1], "title", "title_pos": "top"/"bottom",
  "style": "dashed"/"dotted"/"solid", "color", "fill", "radius", "caption": "(a) ...", "pad"}]`. Panels with
  `caption` get a caption band under the whole figure (`"band": false` for plain captions, `"band_color"`).
- `zooms`: `[{"from": "node id", "to": "panel id", "color"}]` - dashed lines from the node to the inset panel.
- `op_legend`: `{"⊕": "addition", "⊗": "multiplication"}` drawn top-left.
- Panels built from `members` include the members' left/right/above/below labels; captions should fit the
  panel width (keep them short: "(c) Distillation").

### layouts / brackets / frustums / repeat
- `layouts`: `[{"type": "pyramid"|"row"|"column"|"grid", "members": [ids], "origin": [x, y], "gap": 0.3}]` sets
  `pos` of members (layouts run in list order). `origin` is the lower-left `pos` of the first member for `row`,
  `pyramid` and `grid`; for `column` it is the top-left and members go downward. `pyramid` stacks upwards and
  centres each member over the first (largest) one (`"center": 0` = left-aligned); `row` (`"valign":
  "center"|"bottom"`), `column` (`"halign"`), `grid` (`"cols"`).
  **Chaining**: `"right_of": "node id"` (any node placed earlier, e.g. the last member of a previous layout)
  starts the layout `dx` (default 0.6) right of that node's visible right edge, so only the first layout needs
  coordinates; `origin[1]` (or `dy` relative to the reference) still sets y.
  Combine with `"size": "auto"` boxes to build transformer blocks without coordinates.
- `brackets`: `[{"members": [...] or "x0", "x1", "label", "color", "pad", "y"}]` - section brackets on one
  common baseline under the figure (UniAD style). A bracket is widened to fit its label, and neighbouring
  brackets that would overlap are split at their midpoint.
- `frustums`: `[{"to": "slab id", "camera": [x, y] or "from": "node id", "color", "alpha"}]` - camera rays onto
  a slab's top face (PETR / LSS). `"from": "cams"` puts the apex on top of that node (e.g. the camera ring),
  which ties the frustum to the cameras; `camera` is a free point in data units.
- panel `"repeat": "× 6"` writes the repetition count beside a filled panel (BEVFormer encoder).

### Placing things by hand
Run `render_arch.py ... --grid` to get `<out>_grid.png` with a labelled 1-unit data-coordinate grid, then read
positions for `pos`, `texts`, `arrows` and panel `rect` directly from it.

### Math
Labels use matplotlib mathtext: subscripts/superscripts, Greek, `\mathbf`, `\mathcal`, `\tilde`, `\hat`, `\times`,
`\otimes`, `\oplus` work. `\mathbb` and LaTeX packages do not (no LaTeX is used); write "E" or words instead.

### groups / legend
`groups`: dashed frame around members (labels included; members may be on different rows). `label_pos`: `top-left`, `top-right`, `bottom-left`,
`bottom-right`, `above`. `legend`: ordered map kind -> text, drawn as a row of mini blocks under the figure.

## Pipeline spec (`render_pipeline.py`)

```json
{
 "type": "pipeline", "venue": "cvpr-full", "platform_height": 0.25, "title_gap": 0.7,
 "platforms": [{"id": "sense", "title": "Sensing", "x": 0.0, "w": 2.6, "l": 4.2, "color": "#E3EEF8"}],
 "nodes": [{"id": "cam", "type": "phone", "platform": "sense", "at": [1.1, 1.7],
            "label": "Phone camera\n30 fps", "label_side": "top"}],
 "flows": [{"from": "cam", "to": "lane", "color": "data"}],
 "notes": [{"text": "frames + timestamps", "platform": "sense", "at": [1.6, 3.6]}]
}
```

World axes: +x runs to the lower right (pipeline direction), +y to the lower left, z up.
Lay platforms out along +x (`x` = 0, 4, 8 ... with `w` about 3); stack parallel workers along +y.

| Section | Keys |
|---|---|
| `platforms[]` | `id`, `title` (bold, one row above the scene), `x`, `y`, `w` (along x), `l` (along y), `color`, `texture` (e.g. `{"type": "road"}` on the top face) |
| `nodes[]` | `screen` (texture spec shown on a phone/monitor screen or on `frames` cards), `params.landscape` (phone), `params.w` (monitor width), `params.value` 0-1 (gauge); `id`, `type` (`phone camera gpu/worker gpu_card chip npu_chip/soc server car monitor/hmi warning module stack cloud gauge frames`), `platform`, `at` = [x, y] relative to the platform corner, `color` (kind or hex; for gpu = fin colour), `params` (extra icon args, e.g. `{"w": 1.6, "fins": 6}` or `{"units": 2}`), `label`, `label_side` (`top below left right plane`), `label_offset` [dx, dy] in screen units, `label_color` |
| `flows[]` | `from`, `to`, `color` (`main data accent lateral` or hex), `width`, `start_pad`, `end_pad`, `label` (decal on the floor) |
| `notes[]` | `text`, `platform`, `at`, `on_plane` (true = decal on the floor reading along +x; false = flat text, `z` height) |

Placement tips: icons need about 1.5-1.8 units of spacing along y so upright labels fit; if the checker
reports `label on icon:X`, try another `label_side`, then a small `label_offset` such as `[0, -0.3]`.
Decals (`label_side: "plane"`) are hidden by any taller icon standing in front (+y) of them.

### Layout recipes
- **Multi-head (YOLOP-style)**: put the shared backbone in row 0, the neck in row 1, and each task head + its output
  as a pair in another row (2 above or -1 below); see `assets/examples/yolop_multitask.json`. Fan the heads out
  with `dx` so their input edges diverge instead of crossing.
- **Encoder-decoder (U-Net)**: encoder in row 0 going right, decoder in row 1 going left (place decoder nodes in
  reverse order with `align` to the matching encoder stage), skip edges `style: "skip"`, `route: "over"` if needed.
- **Figure height**: aim for height <= 0.5 x width for a full-width `figure*` (about 3.5 in); reduce `row_gap`,
  `scale.spatial` or drop the legend when taller.

## Scene spec (`render_scene.py`, ADAS teaser / Figure 1)

```json
{"type": "scene", "venue": "cvpr-col", "lanes": 3, "lane_width": 3.5, "length": 42, "y_scale": 0.45,
 "ego": {"lane": 1, "offset": -0.4, "label": "Ego vehicle\n(phone camera)"},
 "vehicles": [{"id": "lead", "lane": 1, "dist": 16, "label": "Lead car", "distance": "d = 16 m", "ttc": "TTC 1.9 s"},
              {"id": "moto", "lane": 2, "dist": 9, "type": "moto", "box_color": "#00C2FF"}],
 "fcw": {"range": [2, 13], "label": "FCW: brake!"},
 "ldw": {"side": "left", "range": [-2, 9], "label": "LDW: drifting left"},
 "corridor": true, "frustum": true}
```

Isometric world: lanes across +x, driving direction -y (up-right on the page), metres along y are multiplied by
`y_scale` so a 40 m scene stays compact (labels keep real metres). **Lane 0 is the leftmost lane** (drawn at the
far-left / upper side); lane i spans x = [i, i+1] x `lane_width`. The ego front bumper is at y = 0, so an object
`dist` metres ahead is at y = -dist x `y_scale`. All `*_offset` values are **screen data units** (about 1 unit =
1 m across the road; useful range 0.3-3); an explicit offset is strongly preferred and is abandoned only when it
would collide.

| Key | Meaning |
|---|---|
| `lanes`, `lane_width`, `length`, `y_scale` | road geometry (outer lines solid, inner lines dashed) |
| `ego` | `lane`, `offset` (m), `color`, `label`, `label_offset` |
| `vehicles[]` | `id`, `lane`, `offset`, `dist` (m ahead, rear bumper), `type` `car`/`truck`/`bus`/`moto`, `motion` (`"left"`/`"right"` or `{"to_lane": i, "ahead": m}`: red floor arrow for a cut-in / lane change, `motion_color`), `color`, `box3d` (default true), `box_color`, `label`, `distance` (floor arrow + text), `ttc` (red tag), `*_offset` |
| `fcw` | `range` [m, m] red zone in the ego lane, `label`, `label_offset` |
| `ldw` | `side` `left`/`right`, `range`, `label` - yellow band on the lane line |
| `corridor`, `frustum` | green ego corridor (`corridor_range`), camera frustum (`frustum_range`, `frustum_half_angle_tan`, `frustum_color`) |
| `callouts[]` | `{"lane": i, "dist": m, "z": h, "text", "color", "offset"}` (or raw `"at": [x, y(, z)]` world coords) - extra labels with leader lines, e.g. `{"lane": 1, "dist": -2, "z": 1.5, "text": "YOLO + lane seg on GPU"}` points at the ego car |
| `title`, `font_size`, `theme` | optional |

All labels are measured and placed automatically (preferred offset first, then 16 candidates) so they avoid
each other and the vehicles; only pass `*_offset` to change the preferred side.
