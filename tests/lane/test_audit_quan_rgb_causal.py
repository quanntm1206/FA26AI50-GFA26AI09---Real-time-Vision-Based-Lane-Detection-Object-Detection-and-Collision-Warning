"""Causal identity memory cannot turn a missing current lane into metric evidence."""

import pytest

from scripts.audit_quan_rgb_causal import causal_rows


def _row(index, timestamp, status):
    return {"sample_id": f"sample_{index}", "frame_index": index,
            "timestamp_ns": timestamp, "identity_status": status,
            "cross_side_candidate": status == "CROSS_SIDE_PAIR_CANDIDATE"}


def test_memory_is_context_only_and_never_fills_missing_boundary() -> None:
    rows = causal_rows([
        _row(0, 1_000_000_000, "CROSS_SIDE_PAIR_CANDIDATE"),
        _row(1, 1_100_000_000, "ONE_BOUNDARY_ONLY"),
        _row(2, 1_500_000_000, "NO_BOUNDARY"),
    ], max_age_ns=200_000_000)
    assert [row["causal_status"] for row in rows] == [
        "CURRENT_CROSS_SIDE_CANDIDATE", "MEMORY_ONLY_NO_CURRENT_PAIR", "STALE_MEMORY"]
    assert all(row["signed_intrusion_m"] is None and not row["numeric_ready"] for row in rows)


def test_same_side_pair_cannot_bootstrap_memory() -> None:
    rows = causal_rows([_row(0, 1, "SAME_SIDE_PAIR_REJECTED")])
    assert rows[0]["causal_status"] == "NO_VALID_IDENTITY_HISTORY"


def test_nonmonotonic_timestamps_rejected() -> None:
    with pytest.raises(ValueError, match="monotonic"):
        causal_rows([_row(0, 10, "NO_BOUNDARY"), _row(1, 10, "NO_BOUNDARY")])
