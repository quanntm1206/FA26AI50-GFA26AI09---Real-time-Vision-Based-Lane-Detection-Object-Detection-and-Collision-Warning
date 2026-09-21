from pathlib import Path

from scripts.build_assignment_bundles import build_bundles


def test_every_member_bundle_contains_the_full_reference_pipeline(tmp_path: Path) -> None:
    output = tmp_path / "assignments"

    build_bundles(output)

    for member in ("Triết", "Quân", "Khang"):
        bundle = output / member
        for component in ("lane", "detection", "depth"):
            assert (bundle / "src" / "adas_baselines" / component).is_dir()
            assert (bundle / "configs" / component).is_dir()
        for notebook in (
            "00_contract_demo.ipynb",
            "01_lane_baselines.ipynb",
            "02_detection_baselines.ipynb",
            "03_depth_ttc_baselines.ipynb",
        ):
            assert (bundle / "notebooks" / notebook).is_file()
        assert (bundle / "docs" / "integration_pipeline_selection_protocol.md").is_file()
        readme = (bundle / "README.md").read_text(encoding="utf-8")
        assert "full pipeline" in readme.lower()
        assert "10/10/2026" in readme

    assert "ba full pipeline" in (output / "README.md").read_text(encoding="utf-8").lower()
    assert (output / "integration_pipeline_selection_protocol.md").is_file()
