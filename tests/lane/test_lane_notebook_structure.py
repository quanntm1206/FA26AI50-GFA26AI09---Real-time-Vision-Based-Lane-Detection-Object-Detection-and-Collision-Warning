import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_ROOT = ROOT / "Phân chia" / "Quân" / "notebooks"
BASELINE_NOTEBOOKS = (
    "RUN_CANNY_HOUGH_BASELINE.ipynb",
    "RUN_UFLD_TRAINING.ipynb",
    "RUN_LANEATT_TRAINING.ipynb",
    "RUN_RESA_TRAINING.ipynb",
    "RUN_CLRNET_TRAINING.ipynb",
    "RUN_LSTR_TRANSFORMER_TRAINING.ipynb",
)


def _load(name: str) -> dict:
    return json.loads((NOTEBOOK_ROOT / name).read_text(encoding="utf-8"))


def test_all_six_baseline_notebooks_compile_and_use_portable_artifacts() -> None:
    for name in BASELINE_NOTEBOOKS:
        notebook = _load(name)
        combined = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        assert "ADAS_QUAN_ARTIFACT_ROOT" in combined
        assert "validation" in combined.lower()
        assert "final" in combined.lower()
        assert "runtime" in combined.lower()
        assert "summary" in combined.lower()
        assert "E:\\" not in combined
        assert "C:\\Users\\" not in combined
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"{name}:cell{index}")


def test_restart_and_run_all_guards_all_expensive_baseline_actions() -> None:
    for name in BASELINE_NOTEBOOKS:
        combined = "\n".join("".join(cell.get("source", [])) for cell in _load(name)["cells"])
        guards = (
            "MANUAL_CONFIRMATION = \"\"",
            "ALLOW_MANUAL_MUTATIONS",
            "RUN_LSTR_TRAINING = False",
        )
        assert any(guard in combined for guard in guards), name


def test_comparison_notebook_is_analysis_only() -> None:
    combined = "\n".join(
        "".join(cell.get("source", []))
        for cell in _load("COMPARE_LANE_MODELS.ipynb")["cells"]
    )
    assert "lane_scenario_f1_heatmap" in combined
    assert "lane_model_pareto" in combined
    assert "Crossroad" in combined and "false_positives" in combined
    assert "subprocess" not in combined
    assert 'OUTPUT_DIR = ARTIFACT_ROOT / "lane" / "comparison"' in combined
    assert "REFERENCE_CANDIDATES" in combined
    assert 'identity["primary"] is False' in combined
    assert "reference_report_fields" in combined
