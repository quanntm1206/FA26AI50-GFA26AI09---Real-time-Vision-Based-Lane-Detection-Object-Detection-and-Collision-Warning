"""Generate h4v2_protocol_draft.json from route_probe_town06_v2.json."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from h4v2_lib import build_protocol_draft  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build H4 v2 protocol draft from probe JSON.")
    ap.add_argument(
        "--probe",
        type=Path,
        default=HERE / "route_probe_town06_v2.json",
        help="Probe JSON from route_probe.py",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "h4v2_protocol_draft.json",
        help="Output protocol draft path",
    )
    ap.add_argument("--date", default=None, help="ISO date string (default: today)")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    draft = build_protocol_draft(probe, date=args.date or date.today().isoformat())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(draft, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "n_routes": len(draft["routes"]), "verifiable": draft["verifiable_marking_types"]}, indent=1))


if __name__ == "__main__":
    main()
