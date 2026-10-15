# Task 2 report — charts and build code

Every chart and table in `../Task2_Report_FA26AI71.docx` is produced by the code in this folder from result files; no number or picture is made by hand.

| File | Role |
|---|---|
| `t2_data.py` | data layer: `SRC` lists every input file (artifacts on this machine, WSL `adas_object_work`, Khang's `adas-geodepth/results`), loaders and parsers |
| `t2_figs.py` | all charts (matplotlib); palette = dataviz reference categorical slots, validated for colour-blind separation |
| `make_report.py` | builds the .docx (python-docx) and writes `<docx>.manifest.json` with every source path |
| `data/` | small JSON extracted for this report: `paper_values_v1.json` (published numbers + source URL), `bdd_det_stats_v1.json`, `model_sizes_v1.json`, `a73_clips_v1.json`, `integrity_v1.json` |
| `figures/` | the PNG output of `t2_figs.py` (regenerated on every build) |

Re-run (Windows, Python 3.12 with matplotlib, python-docx, opencv-python, numpy):

```bash
python make_report.py --out ../Task2_Report_FA26AI71.docx
```

Paths in `t2_data.SRC` point to the artifact locations on the build machine; on another machine edit those roots first.
