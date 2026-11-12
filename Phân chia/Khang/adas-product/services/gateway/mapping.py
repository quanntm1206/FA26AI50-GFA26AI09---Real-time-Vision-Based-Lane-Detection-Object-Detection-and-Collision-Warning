"""Inference record -> gateway contract.

Inference record (services/inference/engine.py, = ADAS `to_json` + extras):
  objects[]: {track_id, cls, conf, box, z_m, ttc_s, level, in_path, ...extras dropped here}
  lane: {lanes: [[[x, y], ...], ...], ego_idx, marking, state, events} | null
  fcw_level, fuc_status ("off|warmup|fused|offset_rejected", from the range fusion state),
  ms {detect_track, lane, fusion, e2e}, width, height, frame_index, t_s
Gateway frame: {objects (8 fields each), lanes (= lane.lanes or []), fcw_level, fuc_status,
                ms (number = end-to-end ms = ms.e2e, null if absent), ms_detail (per-stage dict, ms)}.
"""

from __future__ import annotations

OBJECT_FIELDS = ("track_id", "cls", "conf", "box", "z_m", "ttc_s", "level", "in_path")


def map_object(o: dict) -> dict:
    out = {k: o.get(k) for k in OBJECT_FIELDS}
    out["box"] = [float(v) for v in o["box"]]
    out["ttc_s"] = None if o.get("ttc_s") is None else float(o["ttc_s"])
    out["in_path"] = bool(o.get("in_path", False))
    out["level"] = int(o.get("level", 0))
    return out


def map_record(rec: dict) -> dict:
    detail = {k: float(v) for k, v in (rec.get("ms") or {}).items()}
    lane = rec.get("lane") or {}
    return {
        "objects": [map_object(o) for o in rec.get("objects", [])],
        "lanes": lane.get("lanes", []),
        "fcw_level": int(rec.get("fcw_level", 0)),
        "fuc_status": rec.get("fuc_status") or "off",
        "ms": detail.get("e2e"),
        "ms_detail": detail,
    }
