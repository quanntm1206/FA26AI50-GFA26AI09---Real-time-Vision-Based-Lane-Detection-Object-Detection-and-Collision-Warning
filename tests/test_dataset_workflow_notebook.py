import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_workflow_notebook_documents_guardrails_and_runs_smoke() -> None:
    notebook_path = ROOT / "notebooks" / "04_dataset_annotation_workflow.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    for required in (
        "Synthetic chỉ dùng train",
        "CVAT",
        "sealed_test",
        "distance_value_m",
        "crossing_allowed_from_ego",
    ):
        assert required in text

    script = """
import json
from pathlib import Path
namespace = {}
notebook = json.loads(Path('04_dataset_annotation_workflow.ipynb').read_text(encoding='utf-8'))
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        exec(compile(''.join(cell['source']), '04_dataset_annotation_workflow.ipynb', 'exec'), namespace)
assert namespace['SMOKE_ONLY'] is True
"""
    environment = os.environ.copy()
    environment.pop("ADAS_DATA_ROOT", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT / "notebooks",
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
