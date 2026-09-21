"""Command-line validation for ADAS manifests and frame JSONL artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import FrameRecord, RunManifest, ValidationError
from .manifests import validate_manifest_files


def validate_path(path: str | Path) -> list[str]:
    target = Path(path)
    if not target.is_file():
        return [f"file not found: {target}"]
    try:
        if target.suffix.lower() == ".jsonl":
            with target.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    FrameRecord.from_dict(json.loads(line))
            return []
        with target.open(encoding="utf-8") as stream:
            RunManifest.from_dict(json.load(stream))
        return validate_manifest_files(target)
    except (OSError, json.JSONDecodeError, ValidationError, TypeError) as error:
        return [str(error)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adas-baselines")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate a manifest JSON or frame JSONL artifact")
    validate.add_argument("path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    errors = validate_path(args.path)
    if errors:
        for error in errors:
            print(f"INVALID: {error}", file=sys.stderr)
        return 1
    print(f"VALID: {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
