# adas-geodepth

Monocular vehicle distance from **similar triangles** (`Z = f·H/h`) with **vehicle-type height priors** from a real
body-type classifier, evaluated on KITTI and integrated with the team's Object + Lane pipeline (handoff `07_KHANG_PIPELINE_HANDOFF`).

- Design: `docs/specs/2026-10-08-geodepth-design.md` · Plan: `docs/plans/2026-10-08-geodepth-plan.md` · Report: `reports/geodepth_report.md`

## Setup
1. Handoff venv (Python 3.11, on a large disk): `run_machine.ps1 -SetupOnly -Author Khang -WorkDir D:\adas_work` → must print `ENV PASS`.
2. `<venv python> -m pip install -e <handoff repo> --no-deps` and `<venv python> -m pip install -e . --no-deps` (this repo).
3. Set env vars from `.env.example` (no path is hardcoded in code or configs).

## Layout
`configs/` YAML (env-var driven) · `src/geodepth/` package (data, perception, depth methods, eval, integration, viz) ·
`scripts/` CLI entry points · `tests/` pytest · `reports/` report + figures · `outputs/` write-once runs (git-ignored).

## Pipeline
See "Reproduce" in `reports/geodepth_report.md` for the ordered command list.
