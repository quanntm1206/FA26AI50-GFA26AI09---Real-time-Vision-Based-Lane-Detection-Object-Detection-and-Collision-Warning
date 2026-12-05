# Datasets

No dataset is stored in git. The project copies are in the Drive folder `ADAS/` (access is given with the submission);
`ADAS/FA26AI50_submission/` indexes them. Use of any third-party dataset is bound by its publisher's terms; the
publisher's page is the source to cite and to download from.

## Collected or produced by the project

| Data | Use in the thesis | Note |
|---|---|---|
| A73 drive of 2026-10-04 (15 segments, 4.31 h, GPS and IMU) | lane and warning evaluation | restricted: raw video and logs are not released |
| A73 object pack (597 frames) | object evaluation | contains road users; restricted |
| Warning labels, onset tables, score files | Chapter 4 | in this repository: `docs/reports/final_RP_data/` |
| CARLA 0.9.16 captures and ground truth | range, TTC, crash and lane-event tests | simulator output |
| Detector training pack built from BDD100K (v2) | detector training | derived from BDD100K, its terms apply |

## Public datasets

| Dataset | Publisher page |
|---|---|
| CULane | https://xingangpan.github.io/projects/CULane.html |
| BDD100K | https://github.com/bdd100k/bdd100k |
| KITTI | https://www.cvlibs.net/datasets/kitti/ |
| nuScenes | https://www.nuscenes.org/ |
| Argoverse 2 (used only in the range/TTC research rungs on branch depth/dev-math-model-20261121; not in the report) | https://www.argoverse.org/av2.html |
| comma2k19 | https://github.com/commaai/comma2k19 |
| CompCars | https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/ |
| MIO-TCD | https://tcd.miovision.com/ |

Local layout: set `ADAS_DATA_ROOT` to the folder that holds the dataset trees before running the training or
evaluation scripts.
