# Third-party code, models and data

This file lists what the project builds on. Each item keeps its own licence; read the upstream licence before reuse.
This repository does not grant rights over third-party material.

## Open-source driver-assistance systems used as comparators (thesis Section 4.5)

| Project | Licence as recorded in the thesis | Use here |
|---|---|---|
| openpilot (https://github.com/commaai/openpilot), tag v0.11.2 | MIT | run for comparison, code not copied into git |
| flowpilot (https://github.com/flowdriveai/flowpilot) | GPL-3.0 | driving model run for comparison (tier B, our warning rule); code not copied into git |
| open-adas (https://github.com/vietanhdev/open-adas) | MIT | warning rule reimplemented in the replay setup |
| Vehicle-CV-ADAS / Lyne-ADAS / self-driving-ish | GPL-3.0 / MIT / Apache-2.0 | run or ported for comparison; commits in thesis Appendix E and Table C.5.1 |

Ported rules are under `scripts/ext75/` and `scripts/ext_fcw/`. Third-party clones and their weights are not in git.

## Model architectures and libraries

Ultralytics (YOLOv8, YOLOv10, YOLO11), CLRNet, UFLD / UFLDv2, LaneATT, RESA, ByteTrack, BoT-SORT, Meta EgoBlur Gen2 (Apache-2.0, face and plate blurring), ONNX Runtime (including the
QNN execution provider), LiteRT. See the thesis references for papers and the upstream repositories for licences.

## Data

See [`datasets/README.md`](datasets/README.md). OpenStreetMap data is © OpenStreetMap contributors, under the
Open Database Licence.
