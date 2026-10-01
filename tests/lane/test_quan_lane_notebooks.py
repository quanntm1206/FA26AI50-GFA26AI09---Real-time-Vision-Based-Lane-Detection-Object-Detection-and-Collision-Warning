import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIR = ROOT / "Phân chia" / "Quân" / "notebooks"

STAGES = (
    "Stage 1 - Preflight",
    "Stage 2 - Locked protocol",
    "Stage 3 - Manual-only train/resume",
    "Stage 4 - Validation and freeze",
    "Stage 5 - Manual-only final test/evaluator",
    "Stage 6 - Standardized runtime",
    "Stage 7 - Normalized summary and provenance",
)


def _load_notebook(name: str) -> dict:
    return json.loads((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))


def _sources(notebook: dict) -> list[str]:
    return ["".join(cell.get("source", [])) for cell in notebook["cells"]]


def test_quan_notebooks_have_the_same_seven_stage_safe_structure() -> None:
    for name in ("RUN_UFLD_TRAINING.ipynb", "RUN_LANEATT_TRAINING.ipynb"):
        notebook = _load_notebook(name)
        sources = _sources(notebook)
        combined = "\n".join(sources)

        positions = [combined.index(stage) for stage in STAGES]
        assert positions == sorted(positions)
        assert "ADAS_PROJECT_ROOT" in combined
        assert "ADAS_DATA_ROOT" in combined
        assert "ADAS_QUAN_ARTIFACT_ROOT" in combined
        assert "lane-baseline-summary-v1" in combined
        assert "validate_lane_baseline_summary" in combined
        assert "/mnt/" not in combined
        assert "C:\\Users\\" not in combined
        assert "E:\\" not in combined

        manual_cells = [
            cell
            for cell in notebook["cells"]
            if "manual-only" in cell.get("metadata", {}).get("tags", [])
        ]
        assert len(manual_cells) == 3
        for cell in manual_cells:
            source = "".join(cell.get("source", []))
            assert "MANUAL_CONFIRMATION" in source
            assert 'MANUAL_CONFIRMATION = ""' in source


def test_ufld_notebook_keeps_local_seed17_primary_and_reference_secondary() -> None:
    notebook = _load_notebook("RUN_UFLD_TRAINING.ipynb")
    combined = "\n".join(_sources(notebook))

    assert "ufld_screen_seed17" in combined
    assert "ufld_official_checkpoint" in combined
    assert "primary=True" in combined
    assert "primary=False" in combined
    assert "0.6934532938009065" not in combined
    assert "0.6965803138675262" not in combined


def test_laneatt_notebook_normalizes_existing_artifact_without_claiming_completion() -> None:
    notebook = _load_notebook("RUN_LANEATT_TRAINING.ipynb")
    combined = "\n".join(_sources(notebook))

    assert "laneatt_screen_seed17" in combined
    assert "normalize_quan_lane_run" in combined
    assert "write_quan_lane_summary" in combined
    assert "incomplete" in combined.lower()
    assert "0.7490834524327348" not in combined


def test_quan_shell_wrappers_are_posix_portable_and_dry_run_by_default() -> None:
    for name in ("train_quan_lane.sh", "evaluate_quan_lane.sh"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert source.startswith("#!/usr/bin/env bash\n")
        assert "ADAS_PROJECT_ROOT" in source
        assert "ADAS_DATA_ROOT" in source
        assert "ADAS_QUAN_ARTIFACT_ROOT" in source
        assert "--execute" in source
        assert "/mnt/" not in source
        assert "C:\\Users\\" not in source
        assert "E:\\" not in source


def test_laneatt_evaluator_reads_config_next_to_models_directory() -> None:
    source = (ROOT / "scripts" / "run_official_lane.sh").read_text(encoding="utf-8")

    assert "checkpoint.parent.parent / 'config.yaml'" in source


def test_quan_notebooks_run_real_validation_and_two_isolated_runtime_repeats() -> None:
    for name in ("RUN_UFLD_TRAINING.ipynb", "RUN_LANEATT_TRAINING.ipynb"):
        combined = "\n".join(_sources(_load_notebook(name)))

        assert "freeze_quan_lane_checkpoint.py" in combined
        assert "finalize_quan_lane_culane.py" in combined
        assert "benchmark_quan_lane.py" in combined
        assert "consolidate_runtime_reports" in combined
        assert "for repeat_index in (1, 2)" in combined
        assert "RUNTIME_COMMAND = []" not in combined
