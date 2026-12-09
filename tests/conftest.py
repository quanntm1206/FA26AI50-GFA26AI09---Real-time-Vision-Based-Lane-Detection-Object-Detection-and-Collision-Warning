"""Mark tests that need files or packages outside git, so a clean checkout runs green without hiding real failures.

Every entry names the file or package it needs. A test is marked `needs_data` / `needs_torch`; it is skipped only when
that file or package is really missing, with the reason printed. `pyproject.toml` deselects `needs_data` by default;
run them with `python -m pytest -m needs_data` on a machine that has the data. Do not add a test here because it
fails: only because it reads something that is not in the repository. Real failures stay red.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Lane artifact tree; follows QUAN_LANE_ARTIFACTS like src/adas_baselines/lane/rv2/paths.py (parent of intrusion_next)
E_LANE = str(Path(os.environ.get("QUAN_LANE_ARTIFACTS", str(ROOT / "artifacts" / "lane" / "intrusion_next"))).parent)
EXT = "external/lane"  # third-party lane repos cloned by setup scripts; .gitignore excludes external/
# rv2 modules read their protocols under QUAN_LANE_ARTIFACTS (src/adas_baselines/lane/rv2/paths.py); follow it here
R4_PROTOCOL = os.environ.get("QUAN_LANE_ARTIFACTS", f"{E_LANE}/intrusion_next") + "/di_round4_20261002/round4_protocol_v1.json"

# node id (or file) -> path it needs. Relative paths are from the repository root.
NEEDS_DATA: dict[str, str] = {
    "tests/depth/test_evaluate_fly_looming_v8.py::test_v8_preregistered_config_preserves_sealed_validation_and_source_hashes": "artifacts/depth/looming_v7",
    "tests/depth/test_evaluate_fly_looming_v9.py::test_v9_config_locks_conservative_fusion_and_v8_evidence": "artifacts/depth/looming_v8",
    "tests/depth/test_evaluate_fly_looming_v10.py::test_v10_config_is_terminal_bounded_combination": "artifacts/depth/looming_v8",
    "tests/depth/test_evaluate_fly_looming_v12.py::test_v12_config_preserves_registry_and_v11_lineage": "artifacts/depth/looming_v11",
    "tests/depth/test_evaluate_fly_looming_v13.py::test_v13_config_locks_v12_source_and_registry": "artifacts/depth/looming_v12",
    "tests/depth/test_evaluate_fly_looming_v14.py::test_v14_config_locks_v12_source_and_registry": "artifacts/depth/looming_v12",
    "tests/depth/test_evaluate_fly_looming_v14_validation.py::test_v14_validation_config_locks_sources_registry_and_no_refit": "artifacts/depth/looming_v14",
    "tests/lane/test_clrnet_finalize.py": f"{EXT}/clrnet",
    "tests/lane/test_clrnet_image_io.py": f"{EXT}/clrnet",
    "tests/lane/test_laneatt_worker_config.py": f"{EXT}/laneatt",
    "tests/lane/test_quan_y_laneatt_coordinates.py::test_official_culane_writer_mask_is_still_present": f"{EXT}/laneatt",
    "tests/lane/test_lstr_notebook.py": f"{EXT}/lstr",
    "tests/lane/test_lstr_transformer.py::test_lstr_screening_config_uses_train_val_without_test_leakage": f"{EXT}/lstr",
    "tests/lane/test_lstr_transformer.py::test_prepare_run_writes_reproducible_config_and_manifest": f"{EXT}/lstr",
    "tests/lane/test_lstr_transformer.py::test_train_run_keeps_relative_run_root_stable_after_official_repo_chdir": f"{EXT}/lstr",
    "tests/lane/test_lstr_transformer.py::test_official_lstr_misc_imports_with_modern_torchvision": f"{EXT}/lstr",
    # these call src/adas_baselines/lane/rv2/marking_a_r4.py, which reads its round-4 protocol at import
    "tests/lane/rv3/test_h3_modules.py::test_augment_rain_night_respects_mask_and_shape": R4_PROTOCOL,
    "tests/lane/rv3/test_h3_modules.py::test_win_path_converts_wsl_mounts": R4_PROTOCOL,
    "tests/test_lane_evidence_figures.py::test_generate_lane_evidence_figures_from_existing_evidence": "artifacts/quan/lane_legal",
    "tests/test_lane_handoff_evidence.py::test_claim_index_covers_six_baselines_and_valid_reference_keys": f"{E_LANE}/comparison",
    # figure_manifest.json also hashes artifacts/quan/lane_legal/* and an E:\ file, which are not in git.
    "tests/test_lane_handoff_evidence.py::test_evidence_figures_and_handoff_are_current": "artifacts/quan/lane_legal",
}

# Files that fail at import when their data is missing: not collected then (listed in the summary).
NEEDS_DATA_AT_IMPORT: dict[str, str] = {
    "tests/lane/rv2/test_marking_v5.py": f"{E_LANE}/intrusion_next",
    "tests/lane/rv2/test_marking_v6.py": f"{E_LANE}/intrusion_next",
    "tests/lane/test_lane_object_range_fixtures.py": ".artifacts/handoffs/lane-object-range-integration-fixtures",
    # these import src/adas_baselines/lane/rv2/marking_a_r4.py, which reads its round-4 protocol at import
    "tests/app/test_live_loopback.py": R4_PROTOCOL,
    "tests/lane/test_bdd_lane_labels.py": R4_PROTOCOL,
    "tests/validation/test_marking_ref.py": R4_PROTOCOL,
}

NEEDS_TORCH: set[str] = {
    "tests/lane/test_lstr_transformer.py::test_official_lstr_misc_imports_with_modern_torchvision",
    "tests/test_run_lane_model_predictions.py::test_clrnet_preprocessing_uses_official_unit_bgr_scale",
    "tests/test_run_ufldv2_predictions.py::test_ufldv2_compatibility_avoids_optional_dali_import",
}
NEEDS_TORCH_AT_IMPORT: set[str] = {
    "tests/app/test_live_loopback.py",
    "tests/lane/test_quan_ac_instance.py",
    "tests/validation/test_marking_ref.py",
}

HAS_TORCH = importlib.util.find_spec("torch") is not None
_not_collected: list[str] = []


def _exists(path: str) -> bool:
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).exists()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    rel = _rel(collection_path)
    if rel in NEEDS_DATA_AT_IMPORT and not _exists(NEEDS_DATA_AT_IMPORT[rel]):
        _not_collected.append(f"{rel}: needs_data, missing {NEEDS_DATA_AT_IMPORT[rel]}")
        return True
    if rel in NEEDS_TORCH_AT_IMPORT and not HAS_TORCH:
        _not_collected.append(f"{rel}: needs_torch, torch not installed")
        return True
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        nodeid = item.nodeid.replace("\\", "/")
        file = nodeid.split("::", 1)[0]
        base = nodeid.split("[", 1)[0]
        need = NEEDS_DATA.get(base) or NEEDS_DATA.get(file) or NEEDS_DATA_AT_IMPORT.get(file)
        if need is not None:
            item.add_marker(pytest.mark.needs_data)
            if not _exists(need):
                item.add_marker(pytest.mark.skip(reason=f"needs_data: missing {need}"))
        if base in NEEDS_TORCH or file in NEEDS_TORCH:
            item.add_marker(pytest.mark.needs_torch)
            if not HAS_TORCH:
                item.add_marker(pytest.mark.skip(reason="needs_torch: torch not installed"))


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    if _not_collected:
        terminalreporter.write_sep("-", f"{len(_not_collected)} test file(s) not collected (missing data or package)")
        for line in _not_collected:
            terminalreporter.write_line(line)
