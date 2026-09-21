import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_p121_notebook_smoke_runs_without_ultralytics_or_checkpoint() -> None:
    script = """
import json
from pathlib import Path
namespace = {}
notebook = json.loads(Path('05_p121_pretraining.ipynb').read_text(encoding='utf-8'))
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        exec(compile(''.join(cell['source']), '05_p121_pretraining.ipynb', 'exec'), namespace)
assert namespace['RUN_FULL_TRAINING'] is False
assert namespace['preflight']['auto_download'] is False
"""
    environment = os.environ.copy()
    environment.pop("ADAS_DATA_ROOT", None)
    environment.pop("ADAS_CHECKPOINT_ROOT", None)
    environment.pop("PYTHONPATH", None)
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
