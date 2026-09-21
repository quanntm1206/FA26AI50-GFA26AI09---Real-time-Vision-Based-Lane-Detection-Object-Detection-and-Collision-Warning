"""CLI for safe P.121 synthetic pretraining and smoke preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.detection.p121 import (  # noqa: E402
    P121ConfigError,
    build_p121_preflight,
    run_p121_training,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P.121 synthetic train-only pretraining")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "detection" / "p121_pretraining.yaml",
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="validate config and local paths only")
    mode.add_argument("--run", action="store_true", help="start Ultralytics training")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.smoke:
            result = build_p121_preflight(
                args.config,
                data_root=args.data_root,
                checkpoint_root=args.checkpoint_root,
                require_checkpoint=False,
            )
        else:
            result = run_p121_training(
                args.config,
                data_root=args.data_root,
                checkpoint_root=args.checkpoint_root,
                project_root=ROOT,
            )
    except P121ConfigError as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
