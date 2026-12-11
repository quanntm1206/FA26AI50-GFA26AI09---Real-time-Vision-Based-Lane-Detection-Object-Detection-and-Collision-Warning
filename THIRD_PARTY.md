# Third-party code, models and data

This file lists what the project builds on. Each item keeps its own licence; read the upstream licence before reuse.
This repository does not grant rights over third-party material.

## Open-source driver-assistance systems used as comparators (thesis Section VI.1.4 and Table 3.2; references [59]–[61] for the three GitHub-only systems)

| Project | Licence as recorded in the thesis | Use here |
|---|---|---|
| openpilot (https://github.com/commaai/openpilot), tag v0.11.2 | MIT | run for comparison, code not copied into git |
| flowpilot (https://github.com/flowdriveai/flowpilot) | GPL-3.0 | driving model run for comparison (tier B, our warning rule); code not copied into git |
| open-adas (https://github.com/vietanhdev/open-adas) | MIT | warning rule reimplemented in the replay setup |
| Vehicle-CV-ADAS / Lyne-ADAS / self-driving-ish | GPL-3.0 / MIT / Apache-2.0 | run or ported for comparison; commits in thesis Table C.5.1 (Appendix C) |

Ported rules are under `scripts/ext75/` and `scripts/ext_fcw/`. Third-party clones and their weights are not in git.

## Model architectures and libraries

Ultralytics (YOLOv8, YOLOv10, YOLO11), CLRNet, UFLD / UFLDv2, LaneATT, RESA, ByteTrack, BoT-SORT, Meta EgoBlur Gen2 (Apache-2.0, face and plate blurring), ONNX Runtime (including the
QNN execution provider), LiteRT. See the thesis references for papers and the upstream repositories for licences.

### Meta EgoBlur Gen2 (face and licence-plate blurring)

The scenario clips in `apps/android/app/src/proto/assets/scenarios/` were blurred with EgoBlur Gen2
(`scripts/ext75/blur_clip.py`). Neither the code nor the weights are in git or in the APK.

- Code: https://github.com/facebookresearch/EgoBlur (Gen2 under `gen2/`), Apache-2.0,
  https://github.com/facebookresearch/EgoBlur/blob/main/LICENSE
- Models `ego_blur_face_gen2.jit` and `ego_blur_lp_gen2.jit`: Apache-2.0 per the model licence agreement on the download
  page, https://www.projectaria.com/tools/egoblur and https://www.projectaria.com/tools/egoblur/license/ (checked
  2026-12-09).
- Paper: arXiv:2308.13093 (the download page asks research users to cite it).

## Data

See [`datasets/README.md`](datasets/README.md) for every dataset, its publisher and its terms. The two the README names
for non-commercial use:

| Dataset | Terms | Use here |
|---|---|---|
| BDD100K (https://www.bdd100k.com/) | images and labels under the BDD100K licence accepted at download (https://bdd-data.berkeley.edu/); the toolkit code (https://github.com/bdd100k/bdd100k) is BSD-3-Clause | detector training and evaluation, non-commercial academic research |
| CULane (https://xingangpan.github.io/projects/CULane.html) | free for academic and non-commercial use, per the dataset page (checked 2026-12-10) | lane-detector training and evaluation, non-commercial academic research |

Neither dataset is stored in git. OpenStreetMap data is © OpenStreetMap contributors, under the
Open Database Licence.

### OpenStreetMap road table in the app

`apps/android/app/src/proto/assets/osm_divided_hcm.bin` (with its header `osm_divided_hcm.json`) is a derived database
built from OpenStreetMap data by `scripts/phone/osm_road_asset.py` (osmium 4.3.2 extract; 63,763 ways inside the
bounding box given in the header).

- Attribution: © OpenStreetMap contributors (https://www.openstreetmap.org/copyright).
- Licence: this road table is made available under the Open Data Commons Open Database License (ODbL) 1.0
  (https://opendatacommons.org/licenses/odbl/1-0/). Any rights in individual contents of the database are licensed
  under the Database Contents License (https://opendatacommons.org/licenses/dbcl/1-0/).
- The ODbL covers this table only; it does not change the terms of the rest of the repository.

## Licences of the main parts (checked 2026-12-11 on the official pages)

The repository code is offered under AGPL-3.0 (see `LICENSE`), because the detector is trained and exported with
Ultralytics code, which is under AGPL-3.0. Data sets keep their own terms; several allow research use only and
forbid commercial use.

| Part | Licence | Official page |
|---|---|---|
| Ultralytics (YOLOv8, YOLOv10, YOLO11 training and export) | AGPL-3.0 | https://github.com/ultralytics/ultralytics/blob/main/LICENSE |
| CLRNet (lane teacher) | Apache-2.0 | https://github.com/Turoad/CLRNet/blob/main/LICENSE |
| Ultra-Fast-Lane-Detection-v2 (lane student) | MIT | https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/master/LICENSE |
| CARLA simulator (code) | MIT | https://github.com/carla-simulator/carla |
| BDD100K | toolkit BSD-3-Clause; images under the BDD100K licence (licence page not reachable on 2026-12-11) | https://github.com/bdd100k/bdd100k |
| CULane | own terms on the page: non-commercial use, no redistribution of the dataset or modified versions | https://xingangpan.github.io/projects/CULane.html |
| KITTI | CC BY-NC-SA 3.0 | https://www.cvlibs.net/datasets/kitti/ |
| nuScenes | CC BY-NC-SA 4.0 with additional terms | https://www.nuscenes.org/terms-of-use |
| Argoverse 2 | data CC BY-NC-SA 4.0; code MIT | https://www.argoverse.org/about.html |
| comma2k19 | MIT (repository) | https://github.com/commaai/comma2k19 |
