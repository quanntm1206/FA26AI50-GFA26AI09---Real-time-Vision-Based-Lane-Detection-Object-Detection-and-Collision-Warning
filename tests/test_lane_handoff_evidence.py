from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = REPO_ROOT / "Phân chia" / "Quân" / "evidence"


def _csv(name: str) -> list[dict[str, str]]:
    with (EVIDENCE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_human_verified_true(value: object) -> bool:
    if isinstance(value, dict):
        if value.get("human_verified") is True:
            return True
        return any(_contains_human_verified_true(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_human_verified_true(item) for item in value)
    return False


def test_reference_census_and_bibtex_are_canonical() -> None:
    rows = _csv("REFERENCES_MASTER.csv")
    required = {
        "citation_key",
        "title",
        "authors",
        "year",
        "venue",
        "DOI",
        "arXiv",
        "official_url",
        "official_code",
        "source_files_where_cited",
        "used_for",
        "evidence_tier",
        "accessed_at",
        "verification_status",
    }
    assert len(rows) == 44
    assert required <= rows[0].keys()
    assert len({row["citation_key"] for row in rows}) == len(rows)
    assert len({row["official_url"] for row in rows}) == len(rows)
    assert all(row["used_for"] for row in rows)
    assert not [row for row in rows if "pending" in row["verification_status"]]

    bib = (EVIDENCE / "references.bib").read_text(encoding="utf-8")
    bib_keys = re.findall(r"(?m)^@\w+\{([^,]+),", bib)
    included = {row["citation_key"] for row in rows if not row["inclusion_status"].startswith("excluded")}
    assert len(bib_keys) == 41
    assert len(set(bib_keys)) == len(bib_keys)
    assert set(bib_keys) == included
    assert bib.count("{") == bib.count("}")


def test_sota_matrix_separates_published_and_local_evidence() -> None:
    rows = _csv("SOTA_EVIDENCE_MATRIX.csv")
    references = {row["reference_id"] for row in _csv("REFERENCES_MASTER.csv")}
    required = {
        "task",
        "dataset",
        "evaluation_protocol",
        "backbone",
        "input_resolution",
        "frame_mode",
        "published_metric",
        "local_metric",
        "checkpoint_availability",
        "code_availability",
        "comparison_class",
        "protocol_mismatch_reason",
        "evidence_tier",
    }
    assert len(rows) == 28
    assert required <= rows[0].keys()
    assert all(row["reference_id"] in references for row in rows)
    assert {row["comparison_class"] for row in rows} <= {"direct", "partial", "not_comparable"}
    assert all(row["protocol_mismatch_reason"] for row in rows)
    for row in rows:
        if row["evidence_origin"] == "local_evidence":
            assert row["published_metric"] == "unavailable"
        else:
            assert row["local_metric"] == "unavailable"


def test_claim_index_covers_six_baselines_and_valid_reference_keys() -> None:
    data = json.loads((EVIDENCE / "CLAIM_TO_EVIDENCE_INDEX.json").read_text(encoding="utf-8"))
    reference_keys = {row["citation_key"] for row in _csv("REFERENCES_MASTER.csv")}
    artifact_reference_ids = set(data["references"])
    baseline_claims = [claim for claim in data["claims"] if claim["id"].endswith("validation_seed17")]

    assert len(baseline_claims) == 6
    assert not _contains_human_verified_true(data)
    for claim in data["claims"]:
        assert set(claim["supporting_reference_keys"]) <= reference_keys
        assert set(claim["supporting_artifact_reference_ids"]) <= artifact_reference_ids
    for claim in baseline_claims:
        assert claim["metric"] != "unavailable"
        for field in ("raw_artifact", "config", "evaluator"):
            artifact = claim[field]
            path = Path(artifact["path"])
            assert path.is_file(), f"Missing {field}: {path}"
            assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
        checkpoint = claim["checkpoint"]
        if checkpoint["path"] is not None:
            assert Path(checkpoint["path"]).is_file()
            assert re.fullmatch(r"[0-9a-f]{64}", checkpoint["sha256"])


def test_evidence_figures_and_handoff_are_current() -> None:
    figures = EVIDENCE / "figures"
    manifest = json.loads((figures / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["manual_metric_entry"] is False
    assert manifest["training_or_inference_run"] is False
    assert len(manifest["figures"]) == 7
    for name in manifest["figures"]:
        assert (figures / f"{name}.png").is_file()
        assert (figures / f"{name}.svg").is_file()
    for source in manifest["source_files"]:
        path = Path(source["path"])
        if not path.is_absolute():
            path = REPO_ROOT / path
        assert path.is_file()
        assert _sha256(path) == source["sha256"]

    handoff = (REPO_ROOT / "Phân chia" / "Quân" / "HANDOFF_LANE_RESEARCH.md").read_text(encoding="utf-8")
    assert "đang chờ final evidence-index integration" not in handoff
    assert "Evidence/reference files đang chờ tích hợp" not in handoff
    for notebook in (
        "RUN_CANNY_HOUGH_BASELINE.ipynb",
        "RUN_UFLD_TRAINING.ipynb",
        "RUN_LANEATT_TRAINING.ipynb",
        "RUN_RESA_TRAINING.ipynb",
        "RUN_CLRNET_TRAINING.ipynb",
        "RUN_LSTR_TRANSFORMER_TRAINING.ipynb",
        "COMPARE_LANE_MODELS.ipynb",
    ):
        assert (REPO_ROOT / "Phân chia" / "Quân" / "notebooks" / notebook).is_file()
