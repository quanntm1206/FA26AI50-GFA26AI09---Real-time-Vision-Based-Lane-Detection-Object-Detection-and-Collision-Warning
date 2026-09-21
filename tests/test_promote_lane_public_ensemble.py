import json
from pathlib import Path

from scripts.promote_lane_public_ensemble import promote_public_ensemble


def _row(image_id: str, tier: str, *, split: str = "train", marker: str = "old") -> dict:
    return {
        "image_id": image_id,
        "image_path": f"images/{image_id}.jpg",
        "width": 100,
        "height": 80,
        "proposed_split": split,
        "markings": [],
        "boundary_groups": [],
        "marker": marker,
        "machine_annotation": {
            "quality_tier": tier,
            "training_eligible": tier in {"high", "medium"},
            "human_verified": False,
        },
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_promotes_only_consensus_improvements_and_preserves_sealed_test(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    output, report = tmp_path / "output.jsonl", tmp_path / "report.json"
    _write(
        source,
        [
            _row("existing-high", "high"),
            _row("promote-me", "low"),
            _row("keep-low", "low"),
            _row("sealed", "low", split="test"),
        ],
    )
    _write(
        candidate,
        [
            _row("promote-me", "medium", marker="new"),
            _row("keep-low", "low", marker="new"),
        ],
    )

    result = promote_public_ensemble(source, candidate, output_path=output, report_path=report)

    rows = {row["image_id"]: row for row in map(json.loads, output.read_text(encoding="utf-8").splitlines())}
    assert rows["promote-me"]["marker"] == "new"
    assert rows["keep-low"]["marker"] == "old"
    assert rows["sealed"]["marker"] == "old"
    assert result["promoted"] == 1
    assert result["sealed_test_rows_changed"] == 0
    assert result["human_verified_true"] == 0
