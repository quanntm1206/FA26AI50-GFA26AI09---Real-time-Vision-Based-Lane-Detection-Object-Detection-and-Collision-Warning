"""Run the full pipeline on a KITTI Tracking sequence or on a video (A73 / dashcam).

  python scripts/01_run.py --kitti-seq 0000 [--max-frames 100]
  python scripts/01_run.py --video X.mp4 --camera <camera-profile-v1.json> [--vn-remap] [--minutes 1]
      [--gps gps.csv] [--start-s 120]

Writes outputs/<utc>_run_<name>/: frames.jsonl (one result per frame), overlay.mp4, run.json (_meta + latency).
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402
from adas.sources import kitti_source, video_source  # noqa: E402


def build(cfg, src, parallel=True, with_lane=True, ego=None):
    from adas.detect import Detector
    from adas.lane import LaneModule, load_profile
    from adas.pipeline import Pipeline

    prof = load_profile(src["profile"], src["width"])
    lane = LaneModule(cfg, prof) if with_lane else None
    det = Detector(cfg)
    return Pipeline(cfg, det, lane, prof.fx, prof.fy, prof.cx, parallel=parallel, ego=ego, cy=prof.cy)


def to_json(r):
    from adas.lane import lanes_to_json

    out = {k: v for k, v in r.items() if k != "lane"}
    if r["lane"]:
        ln = r["lane"]
        out["lane"] = {
            "lanes": lanes_to_json(ln["lanes"]),
            "ego_idx": list(map(int, ln["ego_idx"])),
            "marking": ln["marking"],
            "state": ln["state"],
            "events": ln["events"],
        }
    return out


def latency_summary(rows, warmup):
    ms = (
        {k: np.array([r["ms"][k] for r in rows[warmup:]]) for k in rows[0]["ms"]}
        if len(rows) > warmup
        else {}
    )
    return {
        k: {
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "mean": float(v.mean()),
            "n": int(len(v)),
        }
        for k, v in ms.items()
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kitti-seq")
    g.add_argument("--video")
    g.add_argument("--phone-stream", type=int, metavar="PORT", help="M2: frames streamed by the android_adas app")
    ap.add_argument("--camera", help="camera-profile-v1 JSON (required with --video)")
    ap.add_argument("--gps", help="LaneTeach gps.csv of the video: low-speed FCW gate + time headway")
    ap.add_argument("--gps-from-stream", action="store_true", help="M2: ego speed from the phone frame headers")
    ap.add_argument("--start-s", type=float, default=0.0, help="video: start offset (s)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--vn-remap", action="store_true")
    ap.add_argument("--detector", choices=["pt", "onnx"], help="override config detector.backend")
    ap.add_argument("--name", help="run name suffix (default: source name)")
    ap.add_argument("--fcw-policy", choices=["all_in_path", "lead_only"], help="override config fcw.policy")
    ap.add_argument("--cutin", action="store_true", help="enable the cut-in channel")
    ap.add_argument(
        "--sequential",
        action="store_true",
        help="run lane and object one after another",
    )
    ap.add_argument("--detector-onnx", help="E4: another static ONNX export of D1 (e.g. d1_960x544.onnx); implies --detector onnx")
    ap.add_argument("--clrnet-onnx", help="E4: another CLRNet ONNX (e.g. the int8 one)")
    ap.add_argument("--lane-every", type=int, help="E4: run the lane branch every k-th frame (phone lane_every)")
    ap.add_argument("--no-lane", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--fusion", action="store_true", help="range.fusion_gp on (FUc, Distance_TTC_v2 protocol_v6)")
    ap.add_argument("--blur", action="store_true", help="overlay: pixelate plates / faces (heuristic, VN video)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    if args.fusion:
        cfg["range"]["fusion_gp"]["enabled"] = True
    cfg["detector"]["vn_remap"] = bool(args.vn_remap)
    if args.detector:
        cfg["detector"]["backend"] = args.detector
    if args.detector_onnx:  # sha recorded in the run meta; the config's prefix check is for the default model only
        import onnx

        dims = onnx.load(args.detector_onnx, load_external_data=False).graph.input[0].type.tensor_type.shape.dim
        cfg["models"].update(detector_onnx=args.detector_onnx, detector_onnx_override=True)
        cfg["detector"].update(backend="onnx", imgsz=[dims[2].dim_value, dims[3].dim_value])
    if args.clrnet_onnx:
        cfg["models"].update(clrnet_onnx=args.clrnet_onnx, clrnet_override=True)
    if args.lane_every:
        cfg["lane"]["every"] = args.lane_every
    if args.fcw_policy:
        cfg["fcw"]["policy"] = args.fcw_policy
    if args.cutin:
        cfg["cutin"]["enabled"] = True
    add_import_paths(cfg)
    if args.kitti_seq:
        src = kitti_source(cfg, args.kitti_seq, args.max_frames)
        name = f"kitti_{args.kitti_seq}"
    elif args.phone_stream:
        if not args.camera:
            ap.error("--camera is required with --phone-stream")
        from adas.sources import phone_stream_source

        src = phone_stream_source(args.phone_stream, cfg["lane"]["frame_size"])
        src["profile"] = args.camera
        name = "phone_stream"
    else:
        if not args.camera:
            ap.error("--camera is required with --video")
        src = video_source(
            args.video,
            args.camera,
            cfg["ttc"]["fps"],
            cfg["lane"]["frame_size"],
            args.minutes,
            args.max_frames,
            start_s=args.start_s,
        )
        name = Path(args.video).stem + (f"_t{int(args.start_s)}" if args.start_s else "")
    if args.name:
        name = args.name
    ego = src.get("speed") if args.gps_from_stream else None
    if args.gps:
        from adas.ego_speed import EgoSpeed

        ego = EgoSpeed(args.gps)
    pipe = build(cfg, src, parallel=not args.sequential, with_lane=not args.no_lane, ego=ego)

    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_run_{name}"
    out.mkdir(parents=True, exist_ok=False)
    writer = None
    rows = []
    with open(out / "frames.jsonl", "w", encoding="utf-8") as fj:
        for bgr, t_ns in src["frames"]:
            r = pipe.process(bgr, t_ns)
            rows.append(r)
            fj.write(json.dumps(to_json(r), ensure_ascii=False) + "\n")
            if not args.no_video:
                import cv2

                from adas.overlay import draw

                if writer is None:
                    writer = cv2.VideoWriter(
                        str(out / "overlay.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        cfg["ttc"]["fps"],
                        (bgr.shape[1], bgr.shape[0]),
                    )
                writer.write(draw(bgr, r, blur=args.blur))
    if writer is not None:
        writer.release()
    pipe.close()

    import torch

    lane_events = [e for r in rows if r["lane"] for e in r["lane"]["events"]]
    summary = {
        "n_frames": len(rows),
        "fcw_frames": {
            n: sum(r["fcw_level"] == k for r in rows)
            for k, n in enumerate(["Safe", "Warning", "Critical"])
        },
        "corridor_rule_frames": {
            k: sum(r["corridor_rule"] == k for r in rows) for k in ("lane", "fixed")
        },
        "lane_events": len(lane_events),
        "cutin_frames": sum(bool(r.get("cutin_alert")) for r in rows),
        "fcw_muted_frames": sum(bool(r.get("fcw_muted_low_speed")) for r in rows),
        "gps": args.gps,
        "detector_backend": cfg["detector"].get("backend", "pt"),
        "stream_headers": src.get("headers"),
        "fcw_policy": cfg["fcw"]["policy"],
        "latency_ms": latency_summary(
            rows, min(cfg["latency"]["warmup"], len(rows) // 5)
        ),
        "_meta": {
            "argv": sys.argv,
            "utc": utc,
            "config_sha256": config_sha256(args.config) if args.config else config_sha256(),
            "fusion_fuc": bool(args.fusion),
            "source": name,
            "parallel": not args.sequential,
            "detector_sha256": pipe.det.sha256,
            "lane_sha256": pipe.lane.sha256 if pipe.lane else None,
            "lane_providers": pipe.lane.providers if pipe.lane else None,
            "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu",
            "fy": pipe.range.fy,
            "priors_h_eff": pipe.range.priors,
        },
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} frames -> {out}")


if __name__ == "__main__":
    main()
