from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.parse_a73_lane_telemetry import parse_camera_contracts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _payload_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def build_report(logcat: Path) -> dict[str, Any]:
    contracts = parse_camera_contracts(logcat)
    contract = contracts[-1] if contracts else None
    return {
        "schema": "quan-a73-camera-contract-probe-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if contract is not None else "failed",
        "logcat": str(logcat.resolve()),
        "logcat_sha256": _sha256(logcat),
        "camera_contract_records": len(contracts),
        "camera_contract": contract,
        "camera_contract_checksum_sha256": _payload_sha256(contract) if contract is not None else None,
        "claim_scope": "Samsung A73 CameraX runtime contract; not a calibration accuracy claim",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract the structured Samsung A73 camera contract from logcat.")
    parser.add_argument("--logcat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args.logcat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, indent=2))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
