"""Lane-only eligibility gate for downstream TTC/THW, without inventing risk.

This sidecar does not score collision risk. Object/Range fusion must still
provide valid measurements and its own uncertainty before any warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from adas_baselines.contracts_v2 import TrackLaneRelation


_KNOWN_LANE_STATES = {
    "CENTERED", "APPROACHING_LEFT", "APPROACHING_RIGHT", "INTRUDING_LEFT",
    "INTRUDING_RIGHT", "SEVERE", "RECOVERING",
}


@dataclass(frozen=True, slots=True)
class LaneRiskCandidateGate:
    primary_track_ids: tuple[str, ...]
    conditional_cut_in_ids: tuple[str, ...]
    excluded_track_ids: tuple[str, ...]
    abstained_track_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    timestamp_ns: int

    def to_dict(self) -> dict[str, object]:
        return {
            "primary_track_ids": list(self.primary_track_ids),
            "conditional_cut_in_ids": list(self.conditional_cut_in_ids),
            "excluded_track_ids": list(self.excluded_track_ids),
            "abstained_track_ids": list(self.abstained_track_ids),
            "reason_codes": list(self.reason_codes),
            "timestamp_ns": self.timestamp_ns,
            "risk_score": None,
            "warning_allowed": False,
            "claim_scope": "lane_relation_eligibility_only_no_object_range_risk",
        }


def select_lane_risk_candidates(
    *, relations: Sequence[TrackLaneRelation], lane_state: str,
    timestamp_ns: int, stale_after_ms: float = 300.0,
) -> LaneRiskCandidateGate:
    """Classify eligibility; never promote adjacent/unknown data to TTC risk."""
    if type(timestamp_ns) is not int or timestamp_ns < 0:
        raise ValueError("timestamp_ns must be a non-negative monotonic integer")
    if lane_state not in _KNOWN_LANE_STATES | {"UNKNOWN"}:
        raise ValueError("lane_state is not a contract v2 lane state")
    if isinstance(stale_after_ms, bool) or not isinstance(stale_after_ms, (int, float)) or stale_after_ms <= 0:
        raise ValueError("stale_after_ms must be positive")
    primary: list[str] = []
    cut_in: list[str] = []
    excluded: list[str] = []
    abstained: list[str] = []
    reasons: set[str] = set()
    seen: set[str] = set()
    for relation in relations:
        if not isinstance(relation, TrackLaneRelation):
            raise TypeError("relations must contain TrackLaneRelation")
        if relation.track_id in seen:
            raise ValueError(f"duplicate track_id: {relation.track_id}")
        seen.add(relation.track_id)
        if lane_state == "UNKNOWN":
            abstained.append(relation.track_id)
            reasons.add("LANE_UNKNOWN")
        elif relation.timestamp_ns != timestamp_ns or relation.freshness_ms is None or \
                relation.freshness_ms > stale_after_ms:
            abstained.append(relation.track_id)
            reasons.add("RELATION_STALE_OR_UNTIMED")
        elif relation.uncertainty_m is None:
            abstained.append(relation.track_id)
            reasons.add("RANGE_UNCERTAINTY_UNAVAILABLE")
        elif relation.relation == "SAME_LANE":
            primary.append(relation.track_id)
        elif relation.relation == "CUT_IN":
            cut_in.append(relation.track_id)
        elif relation.relation == "UNKNOWN":
            abstained.append(relation.track_id)
            reasons.update(relation.reason_codes or ("RELATION_UNKNOWN",))
        else:
            excluded.append(relation.track_id)
    return LaneRiskCandidateGate(tuple(primary), tuple(cut_in), tuple(excluded),
                                 tuple(abstained), tuple(sorted(reasons)), timestamp_ns)
