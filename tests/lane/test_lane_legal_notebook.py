import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_lane_legal_notebook_runs_in_smoke_mode() -> None:
    path = ROOT / "notebooks" / "06_lane_legal_intrusion.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook_smoke__"}
    previous = Path.cwd()
    try:
        os.chdir(ROOT / "notebooks")
        with redirect_stdout(StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    finally:
        os.chdir(previous)

    assert namespace["SMOKE_MODE"] is True
    assert len(namespace["LEGAL_RESULTS"]) == 5
    assert namespace["INTRUSION_RESULTS"]["invalid_calibration"]["signed_intrusion_m"] is None
    assert namespace["METRICS"]["mae_cm"] >= 0
    assert namespace["BEV_DEMO_PATH"].is_file()
    assert set(namespace["ORACLE_PREDICTED_COMPARISON"]) == {"oracle", "predicted"}
