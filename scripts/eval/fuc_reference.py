"""FUc range of the teacher boxes of the A73 clip: the range teacher of phone_vs_teacher_v1 (docs/reports/app/phone_vs_teacher_v1.json).

The math is not re-implemented. The FUc of docs/reports/app/kitti_replay_v1.json (range=fuc) is the Python reference the Kotlin port
(depth/RangeEstimators.kt RangeFuc, golden test DepthTtcGoldenTest) mirrors: ADAS_Pipeline_v1 adas.range_ttc.RangeTTC with
adas.range_fusion.GroundFusion on Distance_TTC_v2 dtt. It is loaded by scripts/phone/make_depth_ttc_golden.py (load_reference reads
the two adas modules with `git show` from the pipeline branch, pipeline_cfg builds the config the golden uses), the same loader
scripts/phone/depth_ttc_parity.py uses. This script only feeds the teacher boxes to it, frame by frame in video order (FUc keeps a
running camera offset, so it is online: the first 200 usable boxes are V2-M only, fuc_status "warmup").

Input: the teacher cache of scripts/eval/teacher_cache.py clip, {"frames": [{"video_ms", "img_w", "img_h", "boxes": [{"cls", "conf",
"x1", "y1", "x2", "y2"}]}]} with boxes in phone-bitmap pixels. Boxes with conf < --conf-min (default 0.5, the pseudo-GT confidence of
the object protocol) or a class outside the 7 teacher classes are dropped (the unknown names are counted in the output).

Calibration json (--calib): {"fx", "fy", "cx", "cy", "cam_h_m"} in pixels / metres, optionally "bumper_m" (subtracted from the range,
default 0) and, when the numbers belong to another frame size, "ref_img_w" / "ref_img_h" (+ "principal_point": "frame_centre"):
fx, fy are then scaled by img_w / ref_img_w of the teacher frames and the principal point is the frame centre, like the app does.
scripts/eval/a73_calib.json holds the A73 numbers of the app with the file:line of each value.

Output (the --ref-json of scripts/eval/phone_vs_teacher_range.py), JSON indent 1:
{"params", "summary", "frames": [{"video_ms", "img_w", "img_h", "objects": [{"cls", "conf", "x1", "y1", "x2", "y2",
"range_m" (FUc minus bumper, >= 0), "range_cam_m" (FUc from the camera), "v2m_cam_m", "fuc_status"}]}]}

  python scripts/eval/fuc_reference.py --teacher teacher_clip.json --calib scripts/eval/a73_calib.json --out ref.json \
      [--dtt "E:/Đồ án/Distance_TTC_v2"] [--repo E:/wt_week_pipeline] [--conf-min 0.5] [--bumper-m 1.6]

Heavy imports: none here. The reference needs numpy and Distance_TTC_v2 dtt (scipy / pandas as dtt requires) and git, only when main()
builds it; the pure functions need the standard library only.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phone_vs_teacher_object import CLASSES, load_json, map_class, write_json  # noqa: E402

PHONE_SCRIPTS = HERE.parent / "phone"
DEFAULT_DTT = "E:/Đồ án/Distance_TTC_v2"
DEFAULT_REPO = "E:/wt_week_pipeline"  # any checkout / worktree of the pipeline repo that has origin/pipeline/exp-adas-v1-range-v7
TTC_FILTER = "ls5"  # the TTC filter does not touch the range; ls5 is the one without state across unique track ids
CALIB_KEYS = ("fx", "fy", "cx", "cy", "cam_h_m")


# ---------------------------------------------------------------- pure functions

def _num(v):
    """float, or None for None / NaN / inf."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def load_calib(path):
    """Read and validate a calibration json (see the module docstring). Returns the dict."""
    c = load_json(path)
    missing = [k for k in CALIB_KEYS if k not in c]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    for k in CALIB_KEYS:
        if not (isinstance(c[k], (int, float)) and math.isfinite(c[k]) and c[k] > 0):
            raise ValueError(f"{path}: {k} must be a positive number, got {c[k]!r}")
    if "ref_img_w" in c and not c["ref_img_w"] > 0:
        raise ValueError(f"{path}: ref_img_w must be > 0")
    if c.get("principal_point") not in (None, "frame_centre"):
        raise ValueError(f"{path}: principal_point must be 'frame_centre' or absent")
    return c


def resolve_calib(calib, img_w, img_h):
    """Intrinsics for frames of img_w x img_h: {"fx", "fy", "cx", "cy", "cam_h_m", "bumper_m"}.

    Without "ref_img_w" the numbers are used as given. With it, fx and fy are multiplied by img_w / ref_img_w (the app's
    RangeSizePrior.fyForFrameWidth rule); cx, cy are the frame centre when "principal_point" is "frame_centre", else scaled too.
    """
    out = {"bumper_m": float(calib.get("bumper_m", 0.0)), "cam_h_m": float(calib["cam_h_m"])}
    if "ref_img_w" not in calib:
        out.update({k: float(calib[k]) for k in ("fx", "fy", "cx", "cy")})
        return out
    s = img_w / float(calib["ref_img_w"])
    out["fx"], out["fy"] = float(calib["fx"]) * s, float(calib["fy"]) * s
    if calib.get("principal_point") == "frame_centre":
        out["cx"], out["cy"] = img_w / 2.0, img_h / 2.0
    else:
        out["cx"], out["cy"] = float(calib["cx"]) * s, float(calib["cy"]) * s
    return out


def frame_size(frames):
    """The single (img_w, img_h) of all teacher frames. FUc keeps one camera offset, so mixed sizes are an error."""
    sizes = set()
    for f in frames:
        if "img_w" not in f or "img_h" not in f:
            raise ValueError(f"teacher frame at video_ms={f.get('video_ms')} has no img_w / img_h")
        sizes.add((int(f["img_w"]), int(f["img_h"])))
    if len(sizes) != 1:
        raise ValueError(f"teacher frames must share one size, got {sorted(sizes)}")
    return sizes.pop()


def fuc_reference(frames, calib, make_range_ttc, conf_min=0.5, bumper_m=None):
    """FUc range of every kept teacher box. Returns (frames_out, summary, resolved_calib).

    frames: teacher cache frames. calib: dict from load_calib. make_range_ttc(fy, cy, cam_h_m) returns the reference object with
    update(frame_index, objects, img_h=...) that adds z_m (FUc), z_v2m_m and fuc_status to the objects (RangeTTC of the pipeline).
    bumper_m: overrides calib["bumper_m"] when not None. Frames are processed in video_ms order, one update call per frame.
    """
    frames = sorted(frames, key=lambda f: f["video_ms"])
    if not frames:
        raise ValueError("no teacher frames")
    img_w, img_h = frame_size(frames)
    cam = resolve_calib(calib, img_w, img_h)
    if bumper_m is not None:
        cam["bumper_m"] = float(bumper_m)
    rt = make_range_ttc(cam["fy"], cam["cy"], cam["cam_h_m"])

    unmapped, status, below_conf = Counter(), Counter(), 0
    out_frames, n_obj, tid = [], 0, 0
    for idx, f in enumerate(frames):
        kept = []
        for b in f["boxes"]:
            cls = map_class(b["cls"])
            if cls is None:
                unmapped[str(b["cls"])] += 1
                continue
            if float(b.get("conf", 1.0)) < conf_min:
                below_conf += 1
                continue
            kept.append({"cls": cls, "conf": float(b.get("conf", 1.0)),
                         "x1": float(b["x1"]), "y1": float(b["y1"]), "x2": float(b["x2"]), "y2": float(b["y2"])})
        ref_objs = []
        for k in kept:
            tid += 1  # a unique track id per box: only the range is wanted, no TTC state is shared between boxes
            ref_objs.append({"track_id": tid, "cls": k["cls"], "box": [k["x1"], k["y1"], k["x2"], k["y2"]]})
        res = rt.update(idx, ref_objs, img_h=img_h) if ref_objs else []
        objects = []
        for k, r in zip(kept, res):
            z = _num(r.get("z_m"))
            st = r.get("fuc_status")
            status[str(st)] += 1
            n_obj += 1
            objects.append({**k,
                            "range_m": None if z is None else max(z - cam["bumper_m"], 0.0),
                            "range_cam_m": z,
                            "v2m_cam_m": _num(r.get("z_v2m_m")),
                            "fuc_status": st})
        out_frames.append({"video_ms": int(f["video_ms"]), "img_w": img_w, "img_h": img_h, "objects": objects})
    summary = {"frames": len(out_frames), "objects": n_obj, "fuc_status": dict(status), "boxes_below_conf_min": below_conf,
               "unmapped_teacher_classes": dict(unmapped),
               "objects_without_range": sum(1 for fr in out_frames for o in fr["objects"] if o["range_m"] is None)}
    return out_frames, summary, cam


# ---------------------------------------------------------------- the reference (heavy: git, dtt)

def build_range_ttc_factory(repo, dtt_root, ttc_filter=TTC_FILTER):
    """Factory (fy, cy, cam_h_m) -> RangeTTC of the pipeline branch, built with the config of make_depth_ttc_golden.py."""
    sys.path.insert(0, str(PHONE_SCRIPTS))
    import make_depth_ttc_golden as golden  # noqa: E402  (stdlib only at import)
    dtt_root = Path(dtt_root)
    range_ttc_cls = golden.load_reference(str(repo), dtt_root)

    def make(fy, cy, cam_h_m):
        return range_ttc_cls(golden.pipeline_cfg(dtt_root, ttc_filter, cam_h_m), fy, cy)

    return make


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True, help="teacher cache json of teacher_cache.py clip")
    ap.add_argument("--calib", required=True, help="json with fx, fy, cx, cy, cam_h_m (e.g. scripts/eval/a73_calib.json)")
    ap.add_argument("--out", required=True, help="reference json (the --ref-json of phone_vs_teacher_range.py)")
    ap.add_argument("--dtt", default=DEFAULT_DTT, help="Distance_TTC_v2 checkout")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="pipeline repo with origin/pipeline/exp-adas-v1-range-v7")
    ap.add_argument("--conf-min", type=float, default=0.5, help="teacher boxes below this conf are dropped")
    ap.add_argument("--bumper-m", type=float, default=None, help="subtracted from the range; default = calib bumper_m (else 0)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    teacher = load_json(args.teacher)
    calib = load_calib(args.calib)
    make = build_range_ttc_factory(args.repo, args.dtt)
    frames, summary, cam = fuc_reference(teacher["frames"], calib, make, args.conf_min, args.bumper_m)
    params = {"teacher": str(args.teacher), "teacher_params": teacher.get("params"), "calib": str(args.calib), "resolved_calib": cam,
              "conf_min": args.conf_min, "classes": CLASSES, "dtt": str(args.dtt), "repo": str(args.repo),
              "reference": "adas.range_ttc.RangeTTC + adas.range_fusion.GroundFusion (make_depth_ttc_golden.load_reference), "
                           f"ttc filter {TTC_FILTER}",
              "range_m": "FUc camera range minus bumper_m, floored at 0 (the phone's range_m); range_cam_m is without the bumper"}
    write_json(args.out, {"params": params, "summary": summary, "frames": frames})
    print(json.dumps({"out": str(args.out), **summary}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
