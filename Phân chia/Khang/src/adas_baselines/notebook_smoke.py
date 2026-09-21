"""Dependency-free smoke execution for tutorial notebooks."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NotebookSmokeResult:
    """Summary returned after all notebook code cells execute successfully."""

    path: Path
    code_cells: int


def run_notebook(path: str | Path) -> NotebookSmokeResult:
    """Execute code cells in order without requiring Jupyter or nbconvert."""

    notebook_path = Path(path)
    with notebook_path.open(encoding="utf-8") as stream:
        notebook: dict[str, Any] = json.load(stream)

    namespace: dict[str, Any] = {
        "__name__": "__notebook_smoke__",
        "__file__": str(notebook_path),
    }
    code_cells = 0
    captured_output = StringIO()
    with redirect_stdout(captured_output), redirect_stderr(captured_output):
        for cell_index, cell in enumerate(notebook.get("cells", []), 1):
            if cell.get("cell_type") != "code":
                continue
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            if not isinstance(source, str):
                raise TypeError(f"notebook cell {cell_index} source must be a string or list of strings")
            exec(compile(source, f"{notebook_path}#cell-{cell_index}", "exec"), namespace)
            code_cells += 1

    return NotebookSmokeResult(path=notebook_path, code_cells=code_cells)
