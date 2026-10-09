"""Validate corridor_frames.jsonl against corridor_frame_v1 schema + consistency rules.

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
RUNTIME = GATES.parent / "runtime"
SCHEMA_PATH = CONTRACTS / "corridor_frame_v1.schema.json"

if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from ego_corridor import WIDTH_MAX_M, WIDTH_MIN_M  # noqa: E402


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


def validate_corridor_file(path: str | Path) -> tuple[list[str], dict[str, Any]]:
    """Schema + consistency checks for one corridor_frames.jsonl.

    Consistency:
      - timestamps non-decreasing
      - width in [WIDTH_MIN_M, WIDTH_MAX_M] unless source == virtual (then any > 0)
      - source == virtual => adjacent both assumed and confidence <= 0.3
      - confidence in [0, 1]
      - assignment keys unique per frame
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
    if any(b < a for a, b in zip(ts, ts[1:])):
        errs.append("timestamp_ns not non-decreasing")

    n_detected = n_held = n_virtual = 0
    n_assign = 0
    for i, row in enumerate(rows):
        where = f"line {i + 1}"
        corr = row["corridor"]
        src = corr["source"]
        if src == "detected":
            n_detected += 1
        elif src == "held":
            n_held += 1
        else:
            n_virtual += 1

        conf = corr["confidence"]
        if not (0.0 <= conf <= 1.0):
            errs.append(f"{where}: confidence {conf} out of [0,1]")

        width = corr["width_m"]
        if src == "virtual":
            if not (width > 0):
                errs.append(f"{where}: virtual width_m must be > 0")
            if corr["adjacent_left"] != "assumed" or corr["adjacent_right"] != "assumed":
                errs.append(f"{where}: virtual adjacent must both be assumed")
            if conf > 0.3:
                errs.append(f"{where}: virtual confidence {conf} > 0.3")
        else:
            if not (WIDTH_MIN_M <= width <= WIDTH_MAX_M):
                errs.append(
                    f"{where}: width_m {width} outside [{WIDTH_MIN_M}, {WIDTH_MAX_M}]"
                )

        keys = [a["key"] for a in row["assignments"]]
        n_assign += len(keys)
        if len(keys) != len(set(keys)):
            errs.append(f"{where}: duplicate assignment keys")

        horizon = row.get("horizon")
        if horizon is not None:
            off = horizon.get("offset_deg")
            if off is not None and abs(float(off)) > 5.0:
                errs.append(f"{where}: horizon.offset_deg {off} outside [-5, 5]")

        if len(errs) > 30:
            return errs[:30] + ["... (truncated)"], {}

    stats = {
        "frames": len(rows),
        "assignments": n_assign,
        "source_detected": n_detected,
        "source_held": n_held,
        "source_virtual": n_virtual,
    }
    return errs, stats


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("corridor_frames.jsonl")
    errors, stats = validate_corridor_file(target)
    if errors:
        print("FAIL")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print("PASS", stats)
