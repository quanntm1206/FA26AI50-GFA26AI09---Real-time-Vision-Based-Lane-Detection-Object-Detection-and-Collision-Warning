"""Validate lane_frames.jsonl against lane_frame_v1 schema + consistency rules.

Not wired into gate_handoff/checks REGISTRY (Claude decides later).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

GATES = Path(__file__).resolve().parent
if str(GATES) not in sys.path:
    sys.path.insert(0, str(GATES))

from jsonschema_lite import validate  # noqa: E402

CONTRACTS = GATES.parent / "contracts"
SCHEMA_PATH = CONTRACTS / "lane_frame_v1.schema.json"


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{n}: invalid JSON ({exc.msg})") from exc
    return rows


def validate_lane_file(path: str | Path) -> tuple[list[str], dict[str, Any]]:
    """Schema + consistency checks for one lane_frames.jsonl.

    Consistency:
      - points inside image
      - y strictly decreasing along each lane
      - at most one ego_left and one ego_right per frame
      - timestamps strictly increasing across file
      - status \"ok\" iff lanes non-empty
    """
    path = Path(path)
    schema = _load_schema()
    try:
        rows = _load_jsonl(path)
    except ValueError as exc:
        return [str(exc)], {}

    errs: list[str] = []
    if not rows:
        return [f"{path.name}: empty"], {}

    for i, row in enumerate(rows):
        schema_errs = validate(row, schema)
        if schema_errs:
            return [f"line {i + 1}: {e}" for e in schema_errs[:5]], {}

    ts = [r["timestamp_ns"] for r in rows]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        errs.append("timestamp_ns not strictly increasing")

    n_ok = n_no = n_unavail = 0
    n_lanes = 0
    for i, row in enumerate(rows):
        where = f"line {i + 1}"
        w, h = row["image_wh"]
        lanes = row["lanes"]
        status = row["status"]
        if status == "ok":
            n_ok += 1
        elif status == "no_lanes":
            n_no += 1
        else:
            n_unavail += 1

        if (status == "ok") != (len(lanes) > 0):
            errs.append(f"{where}: status {status!r} inconsistent with {len(lanes)} lanes")

        ego_left = ego_right = 0
        for lane in lanes:
            n_lanes += 1
            side = lane["ego_side"]
            if side == "ego_left":
                ego_left += 1
            elif side == "ego_right":
                ego_right += 1
            pts = lane["points_px"]
            ys = [p[1] for p in pts]
            if any(ys[j] <= ys[j + 1] for j in range(len(ys) - 1)):
                errs.append(f"{where} lane {lane['lane_index']}: y not strictly decreasing")
            for px, py in pts:
                if not (0 <= px < w and 0 <= py < h):
                    errs.append(
                        f"{where} lane {lane['lane_index']}: point ({px},{py}) outside image {w}x{h}"
                    )
                    break
        if ego_left > 1:
            errs.append(f"{where}: more than one ego_left")
        if ego_right > 1:
            errs.append(f"{where}: more than one ego_right")
        if len(errs) > 30:
            return errs[:30] + ["... (truncated)"], {}

    stats = {
        "frames": len(rows),
        "lanes": n_lanes,
        "status_ok": n_ok,
        "status_no_lanes": n_no,
        "status_model_unavailable": n_unavail,
    }
    return errs, stats


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lane_frames.jsonl")
    errors, stats = validate_lane_file(target)
    if errors:
        print("FAIL")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print("PASS", stats)
