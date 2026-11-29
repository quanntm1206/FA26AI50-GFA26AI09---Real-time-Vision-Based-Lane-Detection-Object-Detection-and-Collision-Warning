import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = ROOT / "Phân chia" / "Quân" / "notebooks" / "COMPARE_LANE_MODELS.ipynb"


def _notebook() -> dict[str, object]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_comparison_notebook_is_analysis_only_and_uses_artifact_root() -> None:
    notebook = _notebook()
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])

    assert "ADAS_QUAN_ARTIFACT_ROOT" in source
    assert 'rglob("final_summary.json")' in source
    assert "validate_lane_baseline_summary" in source
    assert "pareto_front" in source
    assert "PRIMARY" in source and "REFERENCE" in source
    assert "missing" in source.lower() and "incomplete" in source.lower()
    assert "subprocess" not in source
    assert "torch" not in source
    assert "train(" not in source
    assert "infer(" not in source


def test_comparison_notebook_restart_and_run_all_with_empty_artifact_root(tmp_path: Path) -> None:
    notebook = _notebook()
    namespace = {"__name__": "__notebook_smoke__"}
    previous_cwd = Path.cwd()
    previous_root = os.environ.get("ADAS_QUAN_ARTIFACT_ROOT")
    os.environ["ADAS_QUAN_ARTIFACT_ROOT"] = str(tmp_path)
    try:
        os.chdir(NOTEBOOK_PATH.parent)
        with redirect_stdout(StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), NOTEBOOK_PATH.name, "exec"), namespace)
    finally:
        os.chdir(previous_cwd)
        if previous_root is None:
            os.environ.pop("ADAS_QUAN_ARTIFACT_ROOT", None)
        else:
            os.environ["ADAS_QUAN_ARTIFACT_ROOT"] = previous_root

    output_dir = tmp_path / "lane" / "comparison"
    assert namespace["DISCOVERED_PATHS"] == []
    assert namespace["PRIMARY_ROWS"] == []
    assert namespace["REFERENCE_ROWS"] == []
    assert namespace["INCOMPLETE_ROWS"]
    assert (output_dir / "lane_model_comparison.csv").is_file()
    assert (output_dir / "lane_model_comparison.json").is_file()
    assert (output_dir / "lane_model_comparison.md").is_file()
    csv_text = (output_dir / "lane_model_comparison.csv").read_text(encoding="utf-8")
    assert "missing" in csv_text
    assert "canny-hough" in csv_text
    assert all(path.resolve().is_relative_to(output_dir.resolve()) for path in namespace["EXPORTED_PATHS"])


def test_notebook_exports_discovered_primary_and_reference_separately(tmp_path: Path) -> None:
    from tests.lane.test_lane_model_comparison import complete_summary

    primary_path = tmp_path / "runs" / "primary" / "final_summary.json"
    reference_path = tmp_path / "references" / "paper" / "final_summary.json"
    primary_path.parent.mkdir(parents=True)
    reference_path.parent.mkdir(parents=True)
    primary_path.write_text(json.dumps(complete_summary(model_id="primary")), encoding="utf-8")
    reference_path.write_text(
        json.dumps(complete_summary(model_id="reference", primary=False)),
        encoding="utf-8",
    )

    notebook = _notebook()
    namespace = {"__name__": "__notebook_smoke__"}
    previous_cwd = Path.cwd()
    previous_root = os.environ.get("ADAS_QUAN_ARTIFACT_ROOT")
    os.environ["ADAS_QUAN_ARTIFACT_ROOT"] = str(tmp_path)
    try:
        os.chdir(NOTEBOOK_PATH.parent)
        with redirect_stdout(StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), NOTEBOOK_PATH.name, "exec"), namespace)
    finally:
        os.chdir(previous_cwd)
        if previous_root is None:
            os.environ.pop("ADAS_QUAN_ARTIFACT_ROOT", None)
        else:
            os.environ["ADAS_QUAN_ARTIFACT_ROOT"] = previous_root

    assert [row["baseline_id"] for row in namespace["PRIMARY_ROWS"]] == ["primary"]
    assert [row["baseline_id"] for row in namespace["REFERENCE_ROWS"]] == ["reference"]
    assert [row["baseline_id"] for row in namespace["PARETO_ROWS"]] == ["primary"]
