# Spec format

Both scripts read one JSON file. Unknown keys are ignored. Coordinates are abstract "data units";
the renderer scales everything to the venue width, so only proportions matter.

## Common keys

| Key | Default | Meaning |
|---|---|---|
| `type` | - | `"arch"` or `"pipeline"` (used by `to_tikz.py`) |
| `venue` | `"cvpr-full"` | print width: `cvpr-col` 3.25 in, `cvpr-full` 6.875, `ieee-col` 3.5, `ieee-full` 7.16, `neurips`/`iclr` 5.5, `icml-col` 3.25, `icml-full` 6.75, `word` 6.27, `slide` 10 |
| `width_in` | - | explicit width in inches (overrides `venue`) |
| `family` | `"sans"` | `"sans"` (Helvetica/Arial/Liberation Sans) or `"serif"` (Times/Liberation Serif) |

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
| `row` | 0 = main row (bottom); 1, 2, ... rows above |
| `align` | id of an earlier node: same left x (stack a neck level above its backbone stage) |
| `x`, `dx`, `dy` | absolute x, or extra horizontal/vertical shift |
| `label`, `sublabel` | first line / second line; sublabel defaults to `C×H×W`; `"dims": false` hides it |
| `label_pos` | `"below"` (default in row 0) or `"above"` (default in other rows) |
| `dashed` | dashed outline (optional / training-only module) |

### edges
| Key | Meaning |
|---|---|
| `from`, `to` | node ids; anchors are chosen automatically (right->left in a row, top->bottom between rows) |
| `style` | `main` (grey), `lateral` (dark blue), `skip`/`optional` (dashed grey), `highlight`, `accent` |
| `color` | explicit colour (overrides style colour) |
| `op` | draw an op node in the middle: `"+"`, `"×"`, `"C"` (concat) ... |
| `label` | small text next to the arrow / under the op |
| `route` | `"over"`: leave from above the source label and curve into the target's top (long skips); `"under"` |
| `rad` | curvature (arc3), negative = bend upwards for left-to-right edges |

### groups / legend
`groups`: dashed frame around members (labels included). `label_pos`: `top-left`, `top-right`, `bottom-left`,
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
| `platforms[]` | `id`, `title` (bold, one row above the scene), `x`, `y`, `w` (along x), `l` (along y), `color` |
| `nodes[]` | `id`, `type` (`phone camera gpu/worker chip/npu server car monitor/hmi warning module stack`), `platform`, `at` = [x, y] relative to the platform corner, `color` (kind or hex; for gpu = fin colour), `params` (extra icon args, e.g. `{"w": 1.6, "fins": 6}` or `{"units": 2}`), `label`, `label_side` (`top below left right plane`), `label_offset` [dx, dy] in screen units, `label_color` |
| `flows[]` | `from`, `to`, `color` (`main data accent lateral` or hex), `width`, `start_pad`, `end_pad`, `label` (decal on the floor) |
| `notes[]` | `text`, `platform`, `at`, `on_plane` (true = decal on the floor reading along +x; false = flat text, `z` height) |

Placement tips: icons need about 1.5-1.8 units of spacing along y so upright labels fit; if the checker
reports `label on icon:X`, try another `label_side`, then a small `label_offset` such as `[0, -0.3]`.
Decals (`label_side: "plane"`) are hidden by any taller icon standing in front (+y) of them.
