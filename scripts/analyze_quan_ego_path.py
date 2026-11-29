from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from adas_baselines.lane.ego_path_analysis import write_qu09_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze frozen CLRNet/LaneATT validation predictions for QU-09.",
    )
    parser.add_argument("--comparison-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--model-ids",
        nargs="+",
        default=["clrnet-r18", "laneatt-r18"],
    )
    parser.add_argument("--required-seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--image-width", type=int, default=1640)
    parser.add_argument("--image-height", type=int, default=590)
    parser.add_argument("--reference-y-ratio", type=float, default=0.95)
    parser.add_argument("--expected-count", type=int, default=9675)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command_args = sys.argv[1:] if argv is None else argv
    report = write_qu09_report(
        comparison_path=args.comparison_json,
        output_root=args.output_root,
        model_ids=tuple(args.model_ids),
        image_width=args.image_width,
        image_height=args.image_height,
        reference_y_ratio=args.reference_y_ratio,
        expected_count=args.expected_count,
        required_seeds=tuple(args.required_seeds),
        command=(sys.executable, str(Path(__file__).resolve()), *command_args),
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output_root / "qu09_ego_path_report.json"),
                "runs": len(report["runs"]),
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
