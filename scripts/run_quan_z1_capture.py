"""Budget-guarded CARLA capture of pre-registered Z1 train/validation routes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from scripts.validate_quan_carla_roadline_dynamic import sha


def run(protocol_path: Path, output_root: Path, *, host: str, port: int) -> dict:
    import carla

    if output_root.exists():
        raise RuntimeError("Z1 output root exists; use a new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    original = (protocol.get("schema") == "quan-z1-rgb-roadline-pilot-protocol-v1"
                and protocol.get("status") == "PRE_REGISTERED_BEFORE_NEW_CAPTURE_OR_TRAINING")
    amended = (protocol.get("schema") == "quan-z1b-rgb-roadline-pilot-protocol-v1"
               and protocol.get("status") == "AMENDED_AFTER_LABEL_QUALITY_ONLY_BEFORE_TRAINING")
    if not (original or amended):
        raise RuntimeError("Z1 protocol mismatch")
    for item in protocol["sources"].values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Z1 source hash mismatch")
    budget = protocol["budget"]
    entries = [(split, route, side)
               for split in ("train", "validation")
               for route in protocol["routes"][split]
               for side in route["sides"]]
    prior_bytes = 0
    if amended:
        prior = protocol["amendment_sources"]["prior_capture_index"]
        if sha(Path(prior["path"])) != prior["sha256"]:
            raise RuntimeError("Z1 prior capture index hash mismatch")
        prior_bytes = json.loads(Path(prior["path"]).read_text(
            encoding="utf-8"))["image_bytes_total"]
        permitted = {(item["split"], item["map"], item["road_id"])
                     for item in protocol["replacement_capture_only"]}
        entries = [(split, route, side) for split, route, side in entries
                   if (split, route["map"], route["road_id"]) in permitted]
        if len(entries) != 4 or prior_bytes != budget["prior_capture_bytes"]:
            raise RuntimeError("Z1 replacement scope/budget mismatch")
    if len(entries) > budget["max_capture_attempts"]:
        raise RuntimeError("Z1 capture attempt cap exceeded")
    output_root.mkdir(parents=True)
    client = carla.Client(host, port)
    client.set_timeout(60.0)
    started = time.monotonic()
    total_bytes = prior_bytes
    rows = []
    status = "CAPTURE_COMPLETE"
    try:
        for split, route, side in entries:
            elapsed = time.monotonic() - started
            if elapsed >= budget["max_gpu_and_carla_seconds"]:
                status = "INCOMPLETE_GLOBAL_TIME_CAP"
                break
            remaining_bytes = budget["max_all_new_capture_bytes"] - total_bytes
            if remaining_bytes <= 0:
                status = "INCOMPLETE_GLOBAL_BYTE_CAP"
                break
            expected_map = "Carla/Maps/" + route["map"]
            if client.get_world().get_map().name != expected_map:
                client.load_world(route["map"])
            if client.get_world().get_map().name != expected_map:
                raise RuntimeError(f"CARLA map load failed: {expected_map}")
            cap = min(budget["per_capture_max_bytes"], remaining_bytes)
            run_name = (f"{split}_{route['map']}_road{route['road_id']}_"
                        f"{side}_s{route['seed']}")
            run_root = output_root / run_name
            log_path = output_root / (run_name + ".log")
            command = [sys.executable, "-m", "scripts.capture_quan_carla_roadline_dynamic",
                       "--run-root", str(run_root), "--host", host, "--port", str(port),
                       "--frames", str(route["frames_per_side"]),
                       "--side", side, "--maneuver", route["maneuver"],
                       "--max-bytes", str(cap),
                       "--max-seconds", str(min(budget["per_capture_max_seconds"],
                                              max(1, int(budget["max_gpu_and_carla_seconds"]-elapsed)))),
                       "--save-semantic-tags", "--map-name", route["map"],
                       "--road-id", str(route["road_id"]),
                       "--station-m", str(route["station_m"]),
                       "--weather", route["weather"], "--seed", str(route["seed"])]
            capture_started = time.monotonic()
            with log_path.open("x", encoding="utf-8") as stream:
                try:
                    completed = subprocess.run(
                        command, stdout=stream, stderr=subprocess.STDOUT,
                        timeout=budget["per_capture_max_seconds"] + 30,
                        check=False)
                    exit_code = completed.returncode
                except subprocess.TimeoutExpired:
                    exit_code = 124
            report_path = run_root / "capture_report.json"
            report = (json.loads(report_path.read_text(encoding="utf-8"))
                      if report_path.is_file() else None)
            consumed = report.get("image_bytes", 0) if report else 0
            total_bytes += consumed
            row = {"run_name": run_name, "split": split,
                   "route_id": route["road_id"], "map": route["map"],
                   "side": side, "seed": route["seed"],
                   "exit_code": exit_code,
                   "elapsed_seconds": time.monotonic()-capture_started,
                   "log_path": str(log_path), "log_sha256": sha(log_path),
                   "report_path": str(report_path) if report else None,
                   "report_sha256": sha(report_path) if report else None,
                   "status": report.get("status") if report else "NO_REPORT",
                   "frames": report.get("frame_count") if report else 0,
                   "image_bytes": consumed}
            rows.append(row)
            if (exit_code != 0 or report is None
                    or report.get("status") != "CAPTURE_COMPLETE"
                    or report.get("frame_count") != route["frames_per_side"]
                    or report.get("route", {}).get("road_id") != route["road_id"]
                    or report.get("map") != "Carla/Maps/" + route["map"]
                    or total_bytes > budget["max_all_new_capture_bytes"]):
                status = "INCOMPLETE_CAPTURE_FAILURE"
                break
            print(json.dumps({"captured": run_name, "image_bytes_total": total_bytes}),
                  flush=True)
    except Exception:
        status = "INCOMPLETE_EXCEPTION"
        raise
    finally:
        result = {"schema": "quan-z1-bounded-capture-run-v1", "status": status,
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "protocol_sha256": sha(protocol_path),
                  "script_sha256": sha(Path(__file__)),
                  "capture_count": len(rows), "planned_capture_count": len(entries),
                  "prior_capture_bytes": prior_bytes,
                  "image_bytes_total": total_bytes,
                  "elapsed_seconds_total": time.monotonic()-started,
                  "rows": rows, "warning_enabled": False}
        with (output_root / "capture_index.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()
    result = run(args.protocol, args.output_root, host=args.host, port=args.port)
    print(json.dumps({k: result[k] for k in (
        "status", "capture_count", "planned_capture_count", "image_bytes_total",
        "elapsed_seconds_total")}))
    return 0 if result["status"] == "CAPTURE_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
