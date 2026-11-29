import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "Phân chia" / "Quân" / "notebooks" / "RUN_RESA_TRAINING.ipynb"


def test_resa_notebook_has_seven_restart_safe_stages_and_fixed_plan() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    namespace = {"__name__": "__notebook_smoke__"}
    previous = Path.cwd()
    try:
        os.chdir(NOTEBOOK.parent)
        with redirect_stdout(StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code" and "manual-only" not in cell.get("metadata", {}).get("tags", []):
                    exec(compile("".join(cell["source"]), NOTEBOOK.name, "exec"), namespace)
    finally:
        os.chdir(previous)

    assert all(f"## {stage}." in source for stage in range(1, 8))
    assert "ADAS_DATA_ROOT" in source
    assert "ADAS_PROJECT_ROOT" in source
    assert "ADAS_QUAN_ARTIFACT_ROOT" in source
    assert namespace["TRAINING_PLAN"] == {
        "seed": 17,
        "backbone": "ResNet-50",
        "epochs": 12,
        "batch_size": 8,
        "input_width": 800,
        "input_height": 288,
    }
    assert namespace["RUNTIME_PROTOCOL"] == {"batch_size": 1, "warmup": 20, "images": 200}


def test_resa_training_evaluation_runtime_and_summary_cells_are_manual_only() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    markers = (
        "MANUAL PREPARE CELL",
        "MANUAL TRAINING CELL",
        "MANUAL VALIDATION CELL",
        "MANUAL FINAL TEST CELL",
        "MANUAL RUNTIME CELL",
        "MANUAL SUMMARY CELL",
    )
    for marker in markers:
        cell = next(cell for cell in notebook["cells"] if marker in "".join(cell.get("source", [])))
        assert "manual-only" in cell.get("metadata", {}).get("tags", [])
        assert "if not ALLOW_MANUAL_MUTATIONS:" in "".join(cell["source"])
        assert "require_output_root(RUN_ROOT)" in "".join(cell["source"])
