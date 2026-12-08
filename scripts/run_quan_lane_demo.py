"""Run the local Lane-only video demo or a reproducible one-shot CLI job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from adas_baselines.lane.demo_preflight import preflight_demo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "archive/android_early_shell/app/src/main/assets/models/models_manifest.json"


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Lane-only qualitative video demo; no intrusion/legal warning")
    command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    command.add_argument("--artifact-root", type=Path,
                         default=Path(os.environ.get("ADAS_QUAN_ARTIFACT_ROOT", str(PROJECT_ROOT / "artifacts")))
                         / "lane" / "demo")
    sub = command.add_subparsers(dest="mode", required=True)
    sub.add_parser("preflight", help="check model, dependencies and output disk without mutation")
    sub.add_parser("web", help="serve only at 127.0.0.1:8765")
    once = sub.add_parser("video", help="process one local video to a new run directory")
    once.add_argument("input", type=Path)
    return command


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.mode == "preflight":
        report = preflight_demo(args.manifest, args.artifact_root)
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return 0 if report["status"] == "ready" else 2
    preflight = preflight_demo(args.manifest, args.artifact_root)
    if preflight["status"] != "ready":
        print(json.dumps(preflight, indent=2, ensure_ascii=True), file=sys.stderr)
        return 2
    from adas_baselines.lane.demo_video import (
        UfldOnnxPredictor, VideoLimits, process_video, verify_model_manifest,
    )

    model_path, model_sha256 = verify_model_manifest(args.manifest)
    if args.mode == "web":
        from adas_baselines.lane.demo_web import create_app

        app = create_app(artifact_root=args.artifact_root, model_path=model_path,
                         model_sha256=model_sha256)
        print("Lane-only demo: http://127.0.0.1:8765 (local only)", flush=True)
        app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False, threaded=True)
        return 0
    output = args.artifact_root / "runs" / uuid4().hex
    predictor = UfldOnnxPredictor(model_path)
    report = process_video(args.input, output, predictor=predictor,
                           model_sha256=model_sha256, limits=VideoLimits())
    print(json.dumps({"run_dir": str(output), "status": report["status"],
                      "processed_frames": report["processed_frames"]}, indent=2,
                     ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
