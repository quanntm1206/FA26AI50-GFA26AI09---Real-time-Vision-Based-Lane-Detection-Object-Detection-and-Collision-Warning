"""CCD external-validity pilot for scale-TTC (E4). Offline research only."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .io_util import write_json

_LINE = re.compile(
    r"^(?P<vid>\d+)\s*,\s*\[(?P<labels>[^\]]*)\]\s*,\s*(?P<start>\d+)\s*,\s*(?P<yt>[^,]+)\s*,\s*(?P<dn>[^,]+)\s*,\s*(?P<weather>[^,]+)\s*,\s*(?P<ego>\w+)\s*$"
)


def parse_crash_ann(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        m = _LINE.match(line.strip())
        if not m:
            continue
        labels = [int(x.strip()) for x in m.group("labels").split(",") if x.strip() != ""]
        ego = m.group("ego").lower() in ("1", "true", "yes", "y")
        rows.append({
            "video_id": m.group("vid"),
            "frame_labels": labels,
            "start_frame": int(m.group("start")),
            "youtube_id": m.group("yt"),
            "daynight": m.group("dn"),
            "weather": m.group("weather"),
            "ego_involved": ego,
        })
    return rows


def run_pilot(ccd_root: Path, out: Path, weights: Path | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    man_path = ccd_root / "ccd_pilot_manifest.json"
    if not man_path.exists():
        return {"status": "BLOCKED_NO_PILOT_MANIFEST", "hint": "run ccd-prep first"}
    man = json.loads(man_path.read_text(encoding="utf-8"))
    ann_path = ccd_root / "annotations" / "Crash-1500.txt"
    anns = parse_crash_ann(ann_path) if ann_path.exists() else []
    ego = [a for a in anns if a.get("ego_involved")]
    lead_stats = []
    for a in ego[:200]:
        labs = a.get("frame_labels") or []
        if not labs:
            continue
        first = next((i for i, v in enumerate(labs) if v == 1), None)
        if first is None:
            continue
        lead_stats.append({"video_id": a["video_id"], "first_positive_idx": first, "start_frame": a.get("start_frame")})
    result: dict[str, Any] = {
        "status": "PILOT_ANNOTATION_STATS",
        "n_crash_copied": len(man.get("copied", {}).get("crash", [])),
        "n_normal_copied": len(man.get("copied", {}).get("normal", [])),
        "n_ego_involved_ann": len(ego),
        "n_ann_total": len(anns),
        "lead_proxy_n": len(lead_stats),
        "weights": str(weights) if weights else None,
        "note": "Annotation-level pilot ready. Full YOLO+ByteTrack+E4 after crash data upload.",
        "limitations": [
            "no ego speed -> A2 not applicable",
            "A1 needs assumed fy for size prior",
            "CCD supports C2/C3 external validity only, not C4",
        ],
    }
    if weights and Path(weights).exists():
        try:
            from ultralytics import YOLO  # noqa: F401
            result["ultralytics"] = True
            result["status"] = "WEIGHTS_PRESENT_ANNOTATION_OK"
        except Exception as e:
            result["ultralytics_error"] = str(e)
    write_json(out / "ccd_pilot_v1.json", result)
    write_json(out / "ccd_ego_lead_proxy.json", {"rows": lead_stats[:100]})
    return result
