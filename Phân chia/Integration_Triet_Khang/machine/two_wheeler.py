"""Two-wheeler grouping layer: rider/pedestrian + motorcycle/bicycle -> one unit.

Pure geometric pairing plus optional track-memory (TwoWheelerGrouper).
Detections keep class_mapping_v1 broad_class; units live only in track_frame two_wheelers[].
"""
from __future__ import annotations

from typing import Any

PERSON_PAIR_LABELS = frozenset({"rider", "pedestrian"})
VEHICLE_LABELS = frozenset({"motorcycle", "bicycle"})
MEMORY_OVERLAP = 0.3
MEMORY_FORGET_FRAMES = 30



def _box(d: dict) -> list[float]:
    return [float(v) for v in d["bbox_xyxy_px"]]


def _wh(box: list[float]) -> tuple[float, float]:
    return max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1])


def horizontal_overlap_ratio(person_box: list[float], vehicle_box: list[float]) -> float:
    """horizontal overlap / min(width_p, width_v)."""
    wp, _ = _wh(person_box)
    wv, _ = _wh(vehicle_box)
    denom = min(wp, wv)
    if denom <= 0:
        return 0.0
    ox = max(0.0, min(person_box[2], vehicle_box[2]) - max(person_box[0], vehicle_box[0]))
    return ox / denom


def _vertical_ok(person_box: list[float], vehicle_box: list[float], *, strict: bool) -> bool:
    """p.bottom in band relative to vehicle; p.top < v.top."""
    _, hv = _wh(vehicle_box)
    if hv <= 0:
        return False
    p_top, p_bot = person_box[1], person_box[3]
    v_top, v_bot = vehicle_box[1], vehicle_box[3]
    if not (p_top < v_top):
        return False
    if strict:
        lo = v_top + 0.3 * hv
        hi = v_bot
    else:
        lo = v_top + 0.2 * hv
        hi = v_bot + 0.1 * hv
    return lo <= p_bot <= hi


def pair_score(person: dict, vehicle: dict) -> float | None:
    """Score for a person-vehicle candidate, or None if geometry fails.

    Pedestrian uses strict thresholds; rider uses the standard band.
    """
    label = person.get("label")
    if label not in PERSON_PAIR_LABELS or vehicle.get("label") not in VEHICLE_LABELS:
        return None
    strict = label == "pedestrian"
    pb, vb = _box(person), _box(vehicle)
    thr = 0.7 if strict else 0.5
    ov = horizontal_overlap_ratio(pb, vb)
    if ov < thr:
        return None
    if not _vertical_ok(pb, vb, strict=strict):
        return None
    return ov


def _union_boxes(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _contact_bottom_centre(box: list[float]) -> list[float]:
    return [(box[0] + box[2]) / 2.0, box[3]]


def _make_group(
    dets: list[dict],
    member_indices: list[int],
    *,
    pairing: str,
    frame_index: int,
    group_serial: int,
) -> dict[str, Any]:
    members = [dets[i] for i in member_indices]
    person_i = next((i for i in member_indices if dets[i]["label"] in PERSON_PAIR_LABELS), None)
    vehicle_i = next((i for i in member_indices if dets[i]["label"] in VEHICLE_LABELS), None)
    boxes = [_box(dets[i]) for i in member_indices]
    union = _union_boxes(boxes)
    if vehicle_i is not None:
        contact = _contact_bottom_centre(_box(dets[vehicle_i]))
        vlab = dets[vehicle_i]["label"]
        subtype = vlab if vlab in ("motorcycle", "bicycle") else "unknown"
        track_id = dets[vehicle_i].get("track_id")
        ridden = person_i is not None
    else:
        contact = _contact_bottom_centre(union)
        subtype = "unknown"
        track_id = dets[person_i].get("track_id") if person_i is not None else None
        ridden = True
    rider_label = None
    if person_i is not None and dets[person_i]["label"] in ("rider", "pedestrian"):
        rider_label = dets[person_i]["label"]
    conf = max(float(d.get("confidence", 0.0)) for d in members)
    if track_id is not None:
        group_id = f"tw_{track_id}"
    else:
        group_id = f"tw_f{frame_index}_{group_serial}"
    return {
        "group_id": group_id,
        "track_id": None if track_id is None else str(track_id),
        "member_indices": list(member_indices),
        "bbox_xyxy_px": [float(v) for v in union],
        "contact_point_px": [float(v) for v in contact],
        "subtype": subtype,
        "ridden": bool(ridden),
        "rider_label": rider_label,
        "confidence": float(conf),
        "pairing": pairing,
    }


def pair_two_wheelers(dets: list[dict], frame_index: int = 0) -> list[dict]:
    """Pure geometric greedy pairing (no track memory)."""
    persons = [(i, d) for i, d in enumerate(dets) if d.get("label") in PERSON_PAIR_LABELS]
    vehicles = [(i, d) for i, d in enumerate(dets) if d.get("label") in VEHICLE_LABELS]
    candidates: list[tuple[float, int, int]] = []
    for pi, p in persons:
        for vi, v in vehicles:
            sc = pair_score(p, v)
            if sc is not None:
                candidates.append((sc, pi, vi))
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[int] = set()
    used_v: set[int] = set()
    groups: list[dict] = []
    serial = 0
    for sc, pi, vi in candidates:
        if pi in used_p or vi in used_v:
            continue
        used_p.add(pi)
        used_v.add(vi)
        groups.append(_make_group(dets, [pi, vi], pairing="geometric", frame_index=frame_index, group_serial=serial))
        serial += 1
    for vi, v in vehicles:
        if vi in used_v:
            continue
        groups.append(_make_group(dets, [vi], pairing="single", frame_index=frame_index, group_serial=serial))
        serial += 1
    for pi, p in persons:
        if pi in used_p:
            continue
        if p.get("label") != "rider":
            continue
        groups.append(_make_group(dets, [pi], pairing="single", frame_index=frame_index, group_serial=serial))
        serial += 1
    return groups


class TwoWheelerGrouper:
    """Stateful pairing: memory of rider_track -> vehicle_track, then greedy geometry."""

    def __init__(self, forget_after: int = MEMORY_FORGET_FRAMES) -> None:
        self.forget_after = int(forget_after)
        self._memory: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        """Forget rider->vehicle pairings (used after runtime warm-up)."""
        self._memory.clear()

    def group(self, dets: list[dict], frame_index: int = 0) -> list[dict]:
        self._forget(frame_index)
        persons = [(i, d) for i, d in enumerate(dets) if d.get("label") in PERSON_PAIR_LABELS]
        vehicles = [(i, d) for i, d in enumerate(dets) if d.get("label") in VEHICLE_LABELS]
        by_tid_v = {str(d["track_id"]): (i, d) for i, d in vehicles if d.get("track_id") is not None}
        used_p: set[int] = set()
        used_v: set[int] = set()
        groups: list[dict] = []
        serial = 0

        for pi, p in persons:
            tid = p.get("track_id")
            if tid is None or p.get("label") != "rider":
                continue
            mem = self._memory.get(str(tid))
            if not mem:
                continue
            partner = by_tid_v.get(str(mem["vehicle_track_id"]))
            if partner is None:
                continue
            vi, v = partner
            if vi in used_v:
                continue
            ov = horizontal_overlap_ratio(_box(p), _box(v))
            if ov < MEMORY_OVERLAP:
                continue
            used_p.add(pi)
            used_v.add(vi)
            groups.append(_make_group(dets, [pi, vi], pairing="memory", frame_index=frame_index, group_serial=serial))
            serial += 1
            self._memory[str(tid)] = {"vehicle_track_id": str(v["track_id"]), "last_frame": frame_index}

        candidates: list[tuple[float, int, int]] = []
        for pi, p in persons:
            if pi in used_p:
                continue
            for vi, v in vehicles:
                if vi in used_v:
                    continue
                sc = pair_score(p, v)
                if sc is not None:
                    candidates.append((sc, pi, vi))
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        for sc, pi, vi in candidates:
            if pi in used_p or vi in used_v:
                continue
            used_p.add(pi)
            used_v.add(vi)
            groups.append(_make_group(dets, [pi, vi], pairing="geometric", frame_index=frame_index, group_serial=serial))
            serial += 1
            p, v = dets[pi], dets[vi]
            if p.get("label") == "rider" and p.get("track_id") is not None and v.get("track_id") is not None:
                self._memory[str(p["track_id"])] = {
                    "vehicle_track_id": str(v["track_id"]),
                    "last_frame": frame_index,
                }

        for vi, v in vehicles:
            if vi in used_v:
                continue
            groups.append(_make_group(dets, [vi], pairing="single", frame_index=frame_index, group_serial=serial))
            serial += 1
        for pi, p in persons:
            if pi in used_p:
                continue
            if p.get("label") != "rider":
                continue
            groups.append(_make_group(dets, [pi], pairing="single", frame_index=frame_index, group_serial=serial))
            serial += 1
            tid = p.get("track_id")
            if tid is not None and str(tid) in self._memory:
                self._memory[str(tid)]["last_frame"] = frame_index
        return groups

    def _forget(self, frame_index: int) -> None:
        drop = [
            tid for tid, mem in self._memory.items()
            if frame_index - int(mem["last_frame"]) > self.forget_after
        ]
        for tid in drop:
            del self._memory[tid]
