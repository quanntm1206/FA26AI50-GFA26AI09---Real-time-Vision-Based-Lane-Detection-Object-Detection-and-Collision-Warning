from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.generate_lane_evidence_figures import generate_evidence_figures


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_generate_lane_evidence_figures_from_existing_evidence(tmp_path: Path) -> None:
    manifest = generate_evidence_figures(REPO_ROOT, tmp_path)

    expected = {
        "accuracy_latency_pareto",
        "baseline_evidence_heatmap",
        "published_vs_local",
        "coverage_robustness",
        "legal_evidence_funnel",
        "calibration_evidence_ladder",
        "reference_coverage",
    }
    assert set(manifest["figures"]) == expected
    assert manifest["manual_metric_entry"] is False
    assert manifest["training_or_inference_run"] is False
    assert manifest["source_files"]
    assert all(source["sha256"] for source in manifest["source_files"])

    for name in expected:
        svg = tmp_path / f"{name}.svg"
        png = tmp_path / f"{name}.png"
        assert svg.is_file() and "<svg" in svg.read_text(encoding="utf-8")
        assert png.is_file()
        with Image.open(png) as image:
            assert image.width >= 1000
            assert image.height >= 600

    stored = json.loads((tmp_path / "figure_manifest.json").read_text(encoding="utf-8"))
    assert stored == manifest
    assert stored["figures"]["coverage_robustness"]["scenario_metrics"] == "unavailable"
