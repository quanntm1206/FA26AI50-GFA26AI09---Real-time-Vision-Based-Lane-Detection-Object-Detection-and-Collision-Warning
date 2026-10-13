"""Safe following-gap assessment for live frames."""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

from adas_baselines.risk.safe_gap import assess, load_rule, select_lead_hybrid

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
    ) -> None:
        self.rule = load_rule(rule_path)
        self.adverse = bool(adverse)
        self.k = float(k)
        # track_id -> deque of (t_ns, range_m)
        self._range_hist: dict[str, deque[tuple[int, float]]] = defaultdict(deque)

    def set_adverse(self, on: bool) -> None:
        self.adverse = bool(on)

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

    def step(
        self,
        frame_id: int,
        t_ns: int,
        risk_rows: list[dict],
        corridor_row: dict | None,
        speed: tuple[float | None, float | None, str],
        *,
        range_offset_m: float = 0.0,
    ) -> dict:
        v_mps, sigma_mps, speed_source = speed
        lead, lead_reasons = select_lead_hybrid(risk_rows or [], corridor_row, int(t_ns))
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
        }
