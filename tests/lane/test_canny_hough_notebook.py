import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "Phân chia" / "Quân" / "notebooks" / "RUN_CANNY_HOUGH_BASELINE.ipynb"


def test_canny_notebook_has_seven_safe_protocol_stages() -> None:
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
    assert namespace["SWEEP_SAMPLE_COUNT"] == 1_200
    assert namespace["RUNTIME_SAMPLE_COUNT"] == 200
    assert namespace["RUNTIME_WARMUP"] == 20


def test_canny_heavy_and_test_mutation_cells_are_manual_only() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    guarded_markers = ("MANUAL SWEEP CELL", "MANUAL FINAL TEST CELL", "MANUAL RUNTIME CELL", "MANUAL SUMMARY CELL")
    for marker in guarded_markers:
        cell = next(cell for cell in notebook["cells"] if marker in "".join(cell.get("source", [])))
        assert "manual-only" in cell.get("metadata", {}).get("tags", [])
        assert "if not ALLOW_MANUAL_MUTATIONS:" in "".join(cell["source"])
        assert "require_output_root(RUN_ROOT)" in "".join(cell["source"])
