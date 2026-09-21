import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_lstr_training_notebook_smoke_cells_run_without_starting_training() -> None:
    path = ROOT / "Phân chia" / "Quân" / "notebooks" / "RUN_LSTR_TRANSFORMER_TRAINING.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook_smoke__"}
    previous = Path.cwd()
    try:
        os.chdir(path.parent)
        with redirect_stdout(StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code" and "manual-only" not in cell.get("metadata", {}).get("tags", []):
                    exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    finally:
        os.chdir(previous)

    assert namespace["MODEL_NAME"] == "LSTR_CULANE"
    assert namespace["OFFICIAL_REVISION"] == "80874dbbc5d72d14e395b3a6dcc2b648b498acfe"
    assert namespace["PREFLIGHT"]["train_samples"] == 88_880
    assert namespace["TRAINING_PLAN"]["epochs"] == 15
    assert namespace["TRAINING_PLAN"]["workers"] == 1
    assert namespace["TRAINING_PLAN"]["max_iter"] == 83_325


def test_lstr_training_cell_isolates_training_in_memory_safe_subprocess() -> None:
    path = ROOT / "Phân chia" / "Quân" / "notebooks" / "RUN_LSTR_TRANSFORMER_TRAINING.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    training_cell = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "# MANUAL TRAINING CELL" in "".join(cell.get("source", []))
    )

    assert "subprocess.run(command" in training_cell
    assert '"MALLOC_ARENA_MAX": "2"' in training_cell
    assert '"--workers", str(WORKERS)' in training_cell
    assert "TRAIN_RESULT = train_run(" not in training_cell
