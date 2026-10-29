"""E4 lane gate: a CLRNet variant (e.g. int8) vs the fp32 CLRNet on the same A73 frames, on the PC.

  python scripts/15_eval_lane_variant.py --variant <clrnet.onnx> [--start-s 228 --dur-s 60 --step 6]

Frames: S1 of protocol_e2_phone.json (LaneTeach 20261004_082052 from 228 s), every --step-th frame of 60 s = 300
frames, resized to lane.frame_size like sources.video_source. Both models go through the lane code of the pipeline
(run_clrnet, ego_geometry_indices, MarkingRef with its own voter per model, same C16 marking model).
Gate (protocol_e4_phone_fast.json): median |x_variant - x_fp32| of the two ego boundaries at rows 0.75 H / 0.95 H
<= 2 px in 1920x1080 pixels, and voted marking type agreement >= 0.95 where both give a type.
"""

import argparse
import datetime
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch  # noqa: F401  load torch's CUDA DLLs before onnxruntime.preload_dlls(), else the lane code's torch import fails

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, file_sha256, load_config  # noqa: E402
from adas.lane import ort_providers  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "parity", HERE / "scripts" / "09_parity.py"
)
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)

SRC_W = 1920  # gate is stated in source-video pixels
GATE_PX, GATE_MARK = 2.0, 0.95


def frames(video: Path, start_s: float, dur_s: float, step: int, size):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    n = int(round(dur_s * cap.get(cv2.CAP_PROP_FPS)))
    for i in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)
    cap.release()


def run(model_path: str, imgs: list, cfg: dict, hold: int = 1):
    import onnxruntime as ort
    from adas_baselines.app.marking_ref import MarkingRef, ego_geometry_indices
    from adas_baselines.app.phone_lane import run_clrnet

    prov = ort_providers(
        cfg["lane"]["providers"]
        if "int8" not in Path(model_path).name
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(model_path, providers=prov)
    mark = ort.InferenceSession(
        cfg["models"]["marking_onnx"], providers=ort_providers(cfg["lane"]["providers"])
    )
    ref = MarkingRef()
    out = []
    for i, (_, bgr) in enumerate(imgs):
        if hold > 1 and i % hold and out:  # app laneEvery=k: the lane branch result is reused on the k-1 frames between
            out.append(out[-1])
            continue
        H, W = bgr.shape[:2]
        lanes = run_clrnet(sess, bgr)
        geo = ego_geometry_indices(lanes, W, H) if lanes else None
        mk = ref.process(bgr, lanes, onnx_session=mark).results if lanes else {}
        types = {
            s: (getattr(mk[s].voted, "type", None) if s in mk and mk[s].voted else None)
            for s in ("left", "right")
        }
        out.append(
            {
                "lanes": [np.asarray(ln["pts"], float) for ln in lanes],
                "ego": (geo[0], geo[1]) if geo is not None else (-1, -1),
                "types": types,
                "H": H,
                "W": W,
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument(
        "--video",
        default=os.environ.get(
            "A73_VIDEO", "{drive}/adas/a73/video/LaneTeach_20261004_082052.mp4"
        ),
    )
    ap.add_argument("--start-s", type=float, default=228.0)
    ap.add_argument("--dur-s", type=float, default=60.0)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--hold", type=int, default=1, help="variant runs on every k-th frame only (app lane_every)")
    a = ap.parse_args()
    drive = HERE.anchor.rstrip("\\/")
    cfg = load_config(HERE / "config.yaml")
    add_import_paths(cfg)
    import onnxruntime as ort

    ort.preload_dlls()
    video = Path(a.video.replace("{drive}", drive))
    imgs = list(frames(video, a.start_s, a.dur_s, a.step, cfg["lane"]["frame_size"]))
    ref = run(cfg["models"]["clrnet_onnx"], imgs, cfg)
    var = run(a.variant, imgs, cfg, a.hold)
    scale = SRC_W / ref[0]["W"]
    px, same, both, ego_ref, ego_var = [], 0, 0, 0, 0
    for r, v in zip(ref, var):
        ego_ref += int(min(r["ego"]) >= 0)
        ego_var += int(min(v["ego"]) >= 0)
        if min(r["ego"]) >= 0 and min(v["ego"]) >= 0:
            for side in (0, 1):
                for fr in (0.75, 0.95):
                    y = fr * r["H"]
                    xr = parity.x_at(r["lanes"][r["ego"][side]], y)
                    xv = parity.x_at(v["lanes"][v["ego"][side]], y)
                    if xr is not None and xv is not None:
                        px.append(abs(xr - xv) * scale)
        for s in ("left", "right"):
            if r["types"][s] is not None and v["types"][s] is not None:
                both += 1
                same += int(r["types"][s] == v["types"][s])
    res = {
        "protocol": "protocols/protocol_e4_phone_fast.json",
        "video": str(video),
        "video_sha256": file_sha256(video),
        "start_s": a.start_s,
        "dur_s": a.dur_s,
        "step": a.step,
        "hold": a.hold,
        "frames": len(imgs),
        "frame_size": cfg["lane"]["frame_size"],
        "ref": cfg["models"]["clrnet_onnx"],
        "ref_sha256": file_sha256(cfg["models"]["clrnet_onnx"]),
        "variant": a.variant,
        "variant_sha256": file_sha256(a.variant),
        "frames_with_ego_ref": ego_ref,
        "frames_with_ego_variant": ego_var,
        "ego_px_median_1920": float(np.median(px)) if px else None,
        "ego_px_p95_1920": float(np.percentile(px, 95)) if px else None,
        "n_px": len(px),
        "marking_agreement": same / both if both else None,
        "n_marking": both,
    }
    res["gate_lane_pass"] = bool(
        res["ego_px_median_1920"] is not None
        and res["ego_px_median_1920"] <= GATE_PX
        and res["marking_agreement"] is not None
        and res["marking_agreement"] >= GATE_MARK
    )
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_lane_variant"
        )
    )
    out.mkdir(parents=True)
    (out / "lane_variant.json").write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "frames",
                    "frames_with_ego_ref",
                    "frames_with_ego_variant",
                    "ego_px_median_1920",
                    "ego_px_p95_1920",
                    "marking_agreement",
                    "n_marking",
                    "gate_lane_pass",
                )
            }
        )
    )
    print("wrote", out / "lane_variant.json")


if __name__ == "__main__":
    main()
