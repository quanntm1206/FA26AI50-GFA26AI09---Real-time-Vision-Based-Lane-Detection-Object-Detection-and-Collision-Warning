# Visual patterns from strong CV / ADAS papers -> how to draw them with this skill

Studied (official repos): CLRNet, YOLOP, HybridNets, LaneATT, BEVFormer, SAM, DETR, UniAD, PETR, StreamPETR,
Sparse4D, MapTR, OpenLane. Use this table to decide which primitive to reach for.

| Pattern | Seen in | Skill feature |
|---|---|---|
| Input frame on a tilted plate, prediction drawn on the output plate | CLRNet, YOLOP, HybridNets | `shape: slab` + `texture` (`road` / `image`) + `overlays` |
| Feature pyramid as stacked flat plates, smaller upwards | YOLOP, HybridNets, CLRNet | `layout: pyramid` container or hand `pos`; `heatmap` / `features` textures |
| Multi-channel tensor as several offset sheets | PETR, StreamPETR, LaneATT | `slices: n` on slab / cuboid |
| Titled dotted panels per stage; sub-figure bands (a)(b)(c) | YOLOP, CLRNet, MapTR | `panels` with `title`, `caption` |
| Bracket section labels under the figure (Backbone, Perception, ...) | UniAD | `brackets` |
| Grey rounded background around a repeated block, "× N" | BEVFormer, Sparse4D | panel `fill` + `repeat: "×6"` |
| Zoom-in inset with dashed connectors | CLRNet, BEVFormer, MapTR | `zooms` |
| Trapezoid encoder / decoder (down-/up-sampling) | PETR, MapTR, SAM (conv) | `shape: trapezoid` |
| Query / token sets: coloured squares, columns, grids | DETR, Sparse4D, StreamPETR, UniAD | `shape: tokens` (`colors`, `grid`) |
| 3D anchor boxes as small wire-frame cubes | Sparse4D, StreamPETR | `shape: anchor` |
| Memory queue / FIFO grid | StreamPETR | `shape: tokens` with `grid: [rows, cols]`, `outline_only` |
| Multi-view camera ring around a top-view ego car | BEVFormer, MapTR, Sparse4D | `shape: camera_ring` |
| BEV grid with cells, ego car and objects | BEVFormer, MapTR, UniAD | slab/cuboid with `texture: bev_scene` (or `bev`); cuboid `grid` for voxel BEV features |
| Camera frustum casting onto the ground / BEV | PETR, LSS | spec key `frustums` (arch) / `frustum` (scene) |
| Point cloud / 3D position points | PETR | `texture: lidar` |
| Attention / correlation matrix | Transformers | `shape: matrix` |
| Top-k / selection symbol (hourglass), ops ⊕ ⊗ | Sparse4D, LaneATT | `shape: op` with `symbol: "topk"` |
| Timeline of frames (history / current / future) | StreamPETR | `shape: timeline` |
| Annotated photo: lane types, object tags (CIPO) | OpenLane | overlays `all_lanes`, `boxes`/`boxes3d` + free `texts` for the tags |
| Teaser scene: road, ego car, 3D boxes, distances, warning zones | ADAS papers (Figure 1) | `render_scene.py` (`type: scene`) |
| Legend boxes on the side explaining symbols | Sparse4D, MapTR, UniAD | `legend` / `op_legend` |

## Recurring style rules observed
- 2-4 saturated hue families per figure, pastel fills (Sparse4D: green/blue/orange/grey), black or dark outlines.
- Serif italic titles are common in transformer papers; sans bold in detection/lane papers - pick one per figure.
- Real data appears at least twice (input and output); intermediate tensors are abstract.
- Repetition is shown once with "× N", never drawn N times.
- Long connections are orthogonal or gently curved; dashed lines mean "optional / zoom / training-only".
