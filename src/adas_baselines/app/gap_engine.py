"""Safe following-gap assessment for live frames."""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

from adas_baselines.risk.safe_gap import (
    LeadHold,
    assess,
    load_rule,
    select_lead_hybrid,
    select_lead_hybrid_img,
)

DEFAULT_RULE = str(Path(__file__).resolve().parents[3] / "configs" / "risk" / "safe_gap_rule_v2.json")


def _sanitize_ttc(ttc: float | None) -> float | None:
    if ttc is None:
        return None
    try:
        v = float(ttc)
    except (TypeError, ValueError):
        return None
    if v < 0.0 or v > 20.0:
        return None
    return v


class GapEngine:
    def __init__(
        self,
        rule_path: str | Path = DEFAULT_RULE,
        adverse: bool = False,
        k: float = 0.0,
        lead_mode: str = "hybrid_img",
        margin_frac: float = 0.2,
        corridor_max_m: float = 40.0,
        lead_hold_s: float = 2.0,
    ) -> None:
        if lead_mode not in ("hybrid", "hybrid_img"):
            raise ValueError(f"unsupported lead_mode: {lead_mode}")
        self.rule = load_rule(rule_path)
        self.adverse = bool(adverse)
        self.k = float(k)
        self.lead_mode = str(lead_mode)
        self.margin_frac = float(margin_frac)
        self.corridor_max_m = float(corridor_max_m)
        self.lead_hold_s = float(lead_hold_s)
        self._lead_hold = LeadHold(hold_s=self.lead_hold_s)
        # track_id -> deque of (t_ns, range_m)
        self._range_hist: dict[str, deque[tuple[int, float]]] = defaultdict(deque)

    def set_adverse(self, on: bool) -> None:
        self.adverse = bool(on)

    def reset_lead_hold(self) -> None:
        """Clear sticky lead state (call on new client session)."""
        self._lead_hold.reset()

    def _ttc_from_risk(self, lead: dict | None) -> float | None:
        if not lead:
            return None
        ttc_obj = lead.get("ttc") or {}
        return _sanitize_ttc(ttc_obj.get("ttc_seconds"))

    def _ttc_s(self, track_id: str | None, t_ns: int, range_m: float | None) -> float | None:
        if track_id is None or range_m is None:
            return None
        hist = self._range_hist[str(track_id)]
        # drop samples older than 1 s
        cutoff = int(t_ns) - 1_000_000_000
        while hist and hist[0][0] < cutoff:
            hist.popleft()
        ttc = None
        if hist:
            t0, r0 = hist[0]
            dt = (int(t_ns) - int(t0)) / 1e9
            if dt > 1e-3 and float(range_m) < float(r0):
                closing = (float(r0) - float(range_m)) / dt
                if closing > 1e-6:
                    ttc = float(range_m) / closing
        hist.append((int(t_ns), float(range_m)))
        while hist and hist[0][0] < cutoff:
            hist.popleft()
        return _sanitize_ttc(ttc)

    def _select_lead(
        self,
        risk_rows: list[dict],
        corridor_row: dict | None,
        track_rows: list[dict] | None,
        lane_row: dict | None,
        t_ns: int,
    ) -> tuple[dict | None, list[str]]:
        if self.lead_mode == "hybrid":
            return select_lead_hybrid(risk_rows or [], corridor_row, int(t_ns))
        track_frame = {"detections": list(track_rows or [])}
        return select_lead_hybrid_img(
            risk_rows or [],
            corridor_row,
            track_frame,
            lane_row,
            int(t_ns),
            margin_frac=self.margin_frac,
            corridor_max_m=self.corridor_max_m,
        )

    def step(
        self,
        frame_id: int,
        t_ns: int,
        risk_rows: list[dict],
        corridor_row: dict | None,
        speed: tuple[float | None, float | None, str],
        *,
        track_rows: list[dict] | None = None,
        lane_row: dict | None = None,
        range_offset_m: float = 0.0,
    ) -> dict:
        v_mps, sigma_mps, speed_source = speed
        lead, lead_reasons = self._select_lead(
            risk_rows or [], corridor_row, track_rows, lane_row, int(t_ns)
        )
        lead_reasons = list(lead_reasons or [])
        if self.lead_hold_s > 0.0:
            lead, hold_reasons = self._lead_hold.update(lead, risk_rows or [], int(t_ns))
            for r in hold_reasons or []:
                if r not in lead_reasons:
                    lead_reasons.append(r)
        if lead is None:
            range_m = None
            range_sigma = None
            lead_id = None
            lead_class = None
        else:
            fused = lead.get("fused") or {}
            range_m = fused.get("range_longitudinal_m")
            if range_m is not None and range_offset_m:
                range_m = float(range_m) - float(range_offset_m)
            range_sigma = fused.get("range_sigma_m")
            lead_id = lead.get("track_id")
            lead_class = lead.get("class") or lead.get("cls") or lead.get("label") or lead.get("broad_class")
        result = assess(
            range_m,
            range_sigma,
            v_mps,
            sigma_mps,
            self.rule,
            adverse=self.adverse,
            k=self.k,
        )
        ttc = self._ttc_from_risk(lead)
        if ttc is None:
            ttc = self._ttc_s(None if lead_id is None else str(lead_id), int(t_ns), result.get("range_m"))
        else:
            # still record history for fallback path on later frames
            if lead_id is not None and result.get("range_m") is not None:
                hist = self._range_hist[str(lead_id)]
                hist.append((int(t_ns), float(result["range_m"])))
                cutoff = int(t_ns) - 1_000_000_000
                while hist and hist[0][0] < cutoff:
                    hist.popleft()
        speed_kmh = None if v_mps is None else float(v_mps) * 3.6
        speed_sigma_kmh = None if sigma_mps is None else float(sigma_mps) * 3.6
        return {
            "frame_id": frame_id,
            "t_ns": int(t_ns),
            "lead_track_id": lead_id,
            "lead_class": lead_class,
            "range_m": result.get("range_m"),
            "range_sigma_m": range_sigma,
            "speed_kmh": speed_kmh,
            "speed_sigma_kmh": speed_sigma_kmh,
            "speed_source": speed_source,
            "required_gap_m": result.get("required_gap_m"),
            "margin_m": result.get("margin_m"),
            "state": result.get("state"),
            "rule_id": result.get("rule_id"),
            "reason_codes": list(result.get("reason_codes") or []),
            "ttc_s": ttc,
            "lead_reasons": list(lead_reasons or []),
            "lead_mode": self.lead_mode,
        }
