import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_ROOT = ROOT / "Phân chia" / "Quân" / "notebooks"


def _load(name: str) -> dict:
    return json.loads((NOTEBOOK_ROOT / name).read_text(encoding="utf-8"))


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def _manual_sources(notebook: dict) -> list[str]:
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and "manual-only" in cell.get("metadata", {}).get("tags", [])
    ]


def test_clrnet_notebook_uses_portable_artifact_root_and_normalized_summary() -> None:
    notebook = _load("RUN_CLRNET_TRAINING.ipynb")
    source = _source(notebook)

    assert "ADAS_QUAN_ARTIFACT_ROOT" in source
    assert "/mnt/e/" not in source
    assert "lane-baseline-summary-v1" in source
    assert "validate_lane_baseline_summary" in source
    assert "14.pth" in source
    assert '"--benchmark-frames", "200"' in source
    assert '"--warmup-iterations", "20"' in source
    assert '"--model", "clrnet"' in source
    assert "freeze_quan_lane_checkpoint.py" in source
    assert "finalize_quan_lane_culane.py" in source
    assert '"--validate"' not in source
    assert len(_manual_sources(notebook)) >= 3


def test_lstr_notebook_freezes_validation_checkpoint_before_full_coverage_test() -> None:
    notebook = _load("RUN_LSTR_TRANSFORMER_TRAINING.ipynb")
    source = _source(notebook)
    manual = "\n".join(_manual_sources(notebook))

    assert "ADAS_QUAN_ARTIFACT_ROOT" in source
    assert "/mnt/e/" not in source
    assert "frozen_checkpoint.json" in manual
    assert 'coverage["prediction_records"]' in manual
    assert "34_680" in manual
    assert "validate_lane_baseline_summary" in manual
    assert "warmup_iterations" in manual and "20" in manual
    assert "measured_iterations" in manual and "200" in manual
    assert len(_manual_sources(notebook)) >= 4


def test_clrnet_and_lstr_dangerous_cells_are_manual_only() -> None:
    for name in ("RUN_CLRNET_TRAINING.ipynb", "RUN_LSTR_TRANSFORMER_TRAINING.ipynb"):
        notebook = _load(name)
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", [])).lower()
            if any(token in source for token in ("subprocess.run(command", "finalize_clrnet_run(", "infer_run(", "official_evaluate(")):
                assert "manual-only" in cell.get("metadata", {}).get("tags", []), (name, source[:80])
